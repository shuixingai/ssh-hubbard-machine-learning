#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""tier1_labels_control_fineE.py —— **对照版** Tier-1 标签：定义完全不动，只加密 E 网格

背景（必读，主文档 §3.3.13 E / `aa_ssh/README.md` §2.6，以及 `tier1_label_resolution_audit_log.txt`）
--------------------------------------------------------------------------------------
生产 Tier-1 标签用 `EF = linspace(0, 2.3, nE=121)` ⇒ `dE = 0.01917`，加上"稳健段 ≥ min_run=3
个网格点"，等于只接受宽度 ≥ `2·dE` 的扩展窗口。实测（D3 + 本次只读审计）：
* `ε_c⁺` 不是 E 网格无关量：生产标签在 `λ∈[0.4, 0.9]` 上被**系统性低估 27–55%**，
  `λ ≥ 0.95` 直接 `nan`/`m_ext=0`（51/260 个点）⇒ **回归目标本身是错的**；
* 机制：承担 `ε_c⁺` 的最外层窗口只有 **3–4 个网格点宽**（Cantor 堆积）⇒ 粗网格必丢。

本脚本做**对照实验**：**标签定义一个字不改**（同样正能侧 `[0,2.3]`、同样 `min_run=3`、
同样 `thr=0.35`、同样 `N1/N2`），只把 `nE` 从 121 提到 2301（`dE=0.001`），
然后重跑 Tier-1，看 `R²` 还剩多少 ⇒ 回答"现有 R² 有多少坐在粗标签上"。
（政策 A/C 的取舍**等这批结果出来再定**，见主文档 §3.3.13 E(6)。）

★ 两处工程决定（都为了**零口径漂移**）
------------------------------------
1. **定义代码不重写**：稳健段/窗口统计直接 `import aa_ssh_lyap_engine as eng` 用
   `eng.window_stats` / `eng.robust_segments` ⇒ 判据逐行同源。
   只把 `lyap`（纯数值内核）替换成**显式 2×2 展开**版：基准实测快 **4–6×**
   （`nE=2301, N=20000`：`matmul` 6.56s → `flat` 1.17s），与旧内核等价到 **4.5e-14**。
   ⇒ 全量 260 点在 `dE=0.001` 下从 ~6.6 h 降到 ~30–60 min。
2. **缓存文件名沿用生产命名**（`tier1_labels_nE{nE}_N1{N1}_N2{N2}_mr{min_run}_{grid_sig}.npz`）
   ⇒ 生产脚本**一个字都不用改**，直接
   `python tier1_mobility_edge_inference.py --nE 2301 --reuse-labels` 就能读。
   `_grid_sig` 与 `label_cache_path` 是生产脚本的逐字副本，并用
   **已知的生产缓存名 `..._250c381a.npz` 当断言**验证副本正确。

用法
----
    python tier1_labels_control_fineE.py --verify-only          # ★ 先跑：用新内核重算 nE=121
                                                               #   全 260 点，与生产缓存逐点对账
    python tier1_labels_control_fineE.py --build --nE 2301      # 建细网格标签缓存（约 30–60 min）
    python tier1_labels_control_fineE.py --build --nE 2301 --quick-n 40   # 冒烟（只算前 40 点，
                                                               #   只写日志不写缓存）
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import aa_ssh_lyap_engine as eng                      # noqa: E402

# ── 与生产脚本逐字一致的配置 ────────────────────────────────────────────
W_MODEL, V_MODEL = 1.0, 0.7
EMAX_T1 = 2.3
N1_DEF, N2_DEF = 8000, 96000
MR_DEF, THR_DEF = eng.DEFAULT_MIN_RUN, eng.DEFAULT_THR
GRID_SIG_PROD = "250c381a"          # ← 生产缓存 `tier1_labels_nE121_..._250c381a.npz` 里的指纹

LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


# ══════════════════════════════════════════════════════ 生产脚本的逐字副本
def _grid_sig(lams, alphas, phis):
    """[逐字副本] 生产脚本 `tier1_mobility_edge_inference._grid_sig`。"""
    s = repr(([float(x) for x in lams], [float(x) for x in alphas], [float(x) for x in phis]))
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:8]


def label_cache_path(nE, N1, N2, min_run, grid_sig):
    """[逐字副本] 生产脚本 `tier1_mobility_edge_inference.label_cache_path`。"""
    return os.path.join(HERE, f"tier1_labels_nE{nE}_N1{N1}_N2{N2}_mr{min_run}_{grid_sig}.npz")


def prod_grids():
    """生产（非 --quick）的 λ / α / φ 网格，逐字副本。"""
    lams = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.97, 0.98]
    alphas = [eng.ALPHA_G, eng.SQRT2_M1, 0.37, 0.7548776662466927, 1.0 / np.pi]
    phis = [0.0, np.pi / 2, np.pi / 4, 3 * np.pi / 4]
    return lams, alphas, phis


# ══════════════════════════════════════════════════════ 快速 Lyapunov 内核
def lyap_fast(E, seq, v, N):
    """与 `eng.lyap` 同一个递推，2×2 矩阵乘**显式展开**（基准快 4–6×，等价到 4.5e-14）。

    数学上与 `eng.lyap` 完全同构（`M` 的四元素、QR 式归一化、`acc += ln‖Q‖` 逐步一致），
    只有"批量 matmul 派发"换成了标量数组的乘加 ⇒ 数值只差浮点结合次序。
    """
    E = np.asarray(E, dtype=float)
    nE = E.size
    q00 = np.ones(nE, dtype=float)
    q01 = np.zeros(nE, dtype=float)
    q10 = np.zeros(nE, dtype=float)
    q11 = np.ones(nE, dtype=float)
    acc = np.zeros(nE, dtype=float)
    E2 = E * E
    invv = 1.0 / v
    m10 = E * invv
    for n in range(N):
        wn = seq[n]
        wm = seq[n - 1] if n > 0 else seq[0]
        iv = invv / wn
        m00 = (E2 - v * v) * iv
        m01 = -E * wm * iv
        m11 = -wm * invv
        n00 = m00 * q00 + m01 * q10
        n01 = m00 * q01 + m01 * q11
        n10 = m10 * q00 + m11 * q10
        n11 = m10 * q01 + m11 * q11
        nrm = np.sqrt(n00 * n00 + n01 * n01 + n10 * n10 + n11 * n11)
        inv = 1.0 / nrm
        q00 = n00 * inv
        q01 = n01 * inv
        q10 = n10 * inv
        q11 = n11 * inv
        acc += np.log(nrm)
    return acc / N


def classify_fast(E, seq, v, N1, N2, thr=THR_DEF):
    """[逐字同构副本] `eng.classify`，只把内核换成 `lyap_fast`。"""
    g1 = lyap_fast(E, seq[:N1], v, N1)
    g2 = lyap_fast(E, seq[:N2], v, N2)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(g1 > 0, g2 / np.maximum(g1, 1e-300), 1.0)
    tiny = (g1 < 1e-300) & (g2 < 1e-300)
    lab = np.where(tiny | (r < thr), "ext", "loc")
    return g1, g2, r, lab


def label_point_fast(nE, lam, alpha, phi, n1=N1_DEF, n2=N2_DEF, e_max=EMAX_T1,
                     min_run=MR_DEF, thr=THR_DEF):
    """与 `eng.label_point` 同一口径（稳健段/窗口统计直接复用引擎里的函数）。"""
    EF = np.linspace(0.0, e_max, int(nE))
    seq = eng.w_seq(n2, W_MODEL, float(lam), float(alpha), float(phi))
    _, g2, _, lab = classify_fast(EF, seq, V_MODEL, n1, n2, thr=thr)
    st = eng.window_stats(EF, lab, min_run=min_run)
    return dict(eps_hi=float(st["hi"]), eps_lo=float(st["lo"]),
                cover_pts=int(st["cover_pts"]), nseg=int(st["nseg"]),
                m_ext=int(st["found"]), gmin=float(g2.min()))


def save_cache(path, keys, res, nE, n1, n2, min_run):
    np.savez(path, keys=np.asarray(keys),
             eps_hi=np.array([res[k]["eps_hi"] for k in keys]),
             eps_lo=np.array([res[k]["eps_lo"] for k in keys]),
             cover_pts=np.array([res[k]["cover_pts"] for k in keys]),
             nseg=np.array([res[k]["nseg"] for k in keys]),
             m_ext=np.array([res[k]["m_ext"] for k in keys]),
             gm=np.array([eng.gm_w(W_MODEL, k[0]) for k in keys]),
             lt=np.array([eng.lam_topo(V_MODEL, W_MODEL) for k in keys]),
             nE=nE, N1=n1, N2=n2, min_run=min_run,
             e_max=EMAX_T1, dE=EMAX_T1 / (int(nE) - 1),
             kernel="flat2x2", definition="control: identical to production except nE",
             note="built by tier1_labels_control_fineE.py")


# ══════════════════════════════════════════════════════ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nE", type=int, default=2301, help="目标点数（dE = 2.3/(nE-1)）")
    ap.add_argument("--N1", type=int, default=N1_DEF)
    ap.add_argument("--N2", type=int, default=N2_DEF)
    ap.add_argument("--min-run", type=int, default=MR_DEF)
    ap.add_argument("--build", action="store_true", help="建标签缓存")
    ap.add_argument("--verify-only", action="store_true", help="用新内核重算 nE=121 并与生产缓存对账")
    ap.add_argument("--quick-n", type=int, default=0, help=">0 时只算前 N 个点（冒烟，不写缓存）")
    ap.add_argument("--force", action="store_true", help="缓存已存在时覆盖")
    args = ap.parse_args()

    t0 = time.time()
    lams, alphas, phis = prod_grids()
    sig = _grid_sig(lams, alphas, phis)
    keys = [(float(l), float(a), float(p)) for l in lams for a in alphas for p in phis]

    say("=" * 104)
    say("tier1_labels_control_fineE.py —— 对照版标签（定义不动，只加密 E 网格）")
    say("=" * 104)
    say(f"  定义：E∈[0, {EMAX_T1}]（正能侧，与生产一致）；min_run={args.min_run}；"
        f"thr={THR_DEF}；N1={args.N1}, N2={args.N2}；w={W_MODEL}, v={V_MODEL}")
    say(f"  内核：flat2x2（基准比 matmul 快 4–6×，等价到 4.5e-14）")
    say(f"  ★ 命名自检：_grid_sig(生产网格) = {sig}（生产缓存名里是 {GRID_SIG_PROD}）"
        f" → {'✅ 一致' if sig == GRID_SIG_PROD else '❌ 不一致，停止'}")
    if sig != GRID_SIG_PROD:
        say("  ⇒ 命名副本不对，缓存文件名会与生产脚本的读取逻辑对不上，终止。")
        with open(os.path.join(HERE, "tier1_labels_control_fineE_log.txt"), "w",
                  encoding="utf-8") as f:
            f.write("\n".join(LOG) + "\n")
        return 2
    say(f"  点数：{len(keys)} = λ {len(lams)} × α {len(alphas)} × φ {len(phis)}")
    say("")

    # ── verify-only：新内核 vs 生产缓存（测的是内核，不是定义）──────────
    if args.verify_only:
        existing = None
        for fn in sorted(os.listdir(HERE)):
            if fn.startswith("tier1_labels_nE121_") and fn.endswith(".npz"):
                existing = os.path.join(HERE, fn)
        if existing is None:
            say("  ⚠️ 找不到生产缓存 tier1_labels_nE121_*.npz，无法对账。")
            return 1
        z = np.load(existing)
        nE_ref = int(z["nE"])
        say(f"【对账】新内核重算 nE={nE_ref}（dE={EMAX_T1/(nE_ref-1):.5f}，全 {len(keys)} 点）"
            f" vs 生产缓存")
        say("-" * 104)
        say(f"  参照：{os.path.basename(existing)}")
        t1 = time.time()
        mism = []
        nbit = 0
        nfin = 0
        maxdev = 0.0
        for i, k in enumerate(keys):
            r = label_point_fast(nE_ref, k[0], k[1], k[2], args.N1, args.N2)
            a, b = r["eps_hi"], float(z["eps_hi"][i])
            if np.isnan(a) and np.isnan(b):
                nbit += 1
            elif a == b:
                nbit += 1
            else:
                mism.append((k, a, b, r["m_ext"], int(z["m_ext"][i])))
            if np.isfinite(a) and np.isfinite(b):
                nfin += 1
                maxdev = max(maxdev, abs(a - b))
            if r["m_ext"] != int(z["m_ext"][i]):
                if not any(mm[0] == k for mm in mism):
                    mism.append((k, a, b, r["m_ext"], int(z["m_ext"][i])))
            if (i + 1) % 40 == 0:
                say(f"    [{i+1:4d}/{len(keys)}] {time.time()-t1:.1f}s")
        say(f"  逐点逐位相同：{nbit}/{len(keys)}（有限值 {nfin} 个，max|Δ|={maxdev:.3e}）")
        say(f"  m_ext / 值不一致：{len(mism)} 处")
        for k, a, b, ma, mb in mism[:20]:
            say(f"    λ={k[0]:.2f} α={k[1]:.6f} φ={k[2]:.6f}：新 {a:.6f}(m_ext={ma}) "
                f"vs 旧 {b:.6f}(m_ext={mb})")
        say("")
        say("  [判读] 若 260/260 逐位相同 ⇒ 换内核**零口径漂移**，细网格结果可与生产直接比。")
        say(f"总用时 {time.time()-t0:.1f}s")
        with open(os.path.join(HERE, "tier1_labels_control_fineE_verify_log.txt"), "w",
                  encoding="utf-8") as f:
            f.write("\n".join(LOG) + "\n")
        return 0

    # ── build ───────────────────────────────────────────────────────────
    out = label_cache_path(args.nE, args.N1, args.N2, args.min_run, sig)
    dE = EMAX_T1 / (args.nE - 1)
    say(f"【build】目标缓存：{os.path.basename(out)}")
    say(f"  nE={args.nE} ⇒ dE={dE:.6f}（生产是 0.01917，加密 ×{0.019167/dE:.1f}）")
    if os.path.exists(out) and not args.force and args.quick_n == 0:
        say("  ⚠️ 缓存已存在；加 --force 覆盖。终止。")
        return 3
    say("")
    ntodo = args.quick_n if args.quick_n > 0 else len(keys)
    res = {}
    t1 = time.time()
    for i, k in enumerate(keys[:ntodo]):
        res[k] = label_point_fast(args.nE, k[0], k[1], k[2], args.N1, args.N2,
                                 min_run=args.min_run)
        if (i + 1) % 10 == 0 or i + 1 == ntodo:
            el = time.time() - t1
            say(f"    [{i+1:4d}/{ntodo}] {el:.1f}s  ETA {el/(i+1)*(ntodo-i-1):.1f}s  "
                f"（λ={k[0]:.2f} α={k[1]:.4f} φ={k[2]:.3f} ε_c="
                f"{res[k]['eps_hi'] if np.isfinite(res[k]['eps_hi']) else float('nan'):+.5f}）")
    if args.quick_n > 0:
        say("  （--quick-n：只冒烟，不写缓存）")
        with open(os.path.join(HERE, "tier1_labels_control_fineE_log.txt"), "w",
                  encoding="utf-8") as f:
            f.write("\n".join(LOG) + "\n")
        return 0
    save_cache(out, keys, res, args.nE, args.N1, args.N2, args.min_run)
    say(f"  已写：{out}")
    say("")
    # 与生产标签并排
    prod = None
    for fn in sorted(os.listdir(HERE)):
        if fn.startswith("tier1_labels_nE121_") and fn.endswith(".npz"):
            prod = os.path.join(HERE, fn)
    if prod:
        z = np.load(prod)
        i0 = {}
        for i, k in enumerate([tuple(kk) for kk in z["keys"]]):
            i0[(float(k[0]), float(k[1]), float(k[2]))] = i
        say("【并排】λ  ε_c(生产 nE121) → ε_c(本网格)  [α=golden, φ=0]；"
            "以及全 20 个 (α,φ) 点里 nan 的个数")
        say("-" * 104)
        say(f"  {'λ':>5s} {'ε_c(121)':>12s} {'ε_c(new)':>12s} {'相对差':>9s} "
            f"{'nan@121':>8s} {'nan@new':>8s} {'m_ext 翻转':>10s}")
        for lam in lams:
            kk = (float(lam), float(eng.ALPHA_G), 0.0)
            a = float(z["eps_hi"][i0[kk]])
            b = res[kk]["eps_hi"]
            rel = f"{(a-b)/b*100:+.1f}%" if (np.isfinite(a) and np.isfinite(b) and b != 0) else "nan/—"
            nn_old = sum(1 for k in keys if k[0] == lam and not np.isfinite(float(z["eps_hi"][i0[k]])))
            nn_new = sum(1 for k in keys if k[0] == lam and not np.isfinite(res[k]["eps_hi"]))
            nflip = sum(1 for k in keys if k[0] == lam
                        and res[k]["m_ext"] != int(z["m_ext"][i0[k]]))
            say(f"  {lam:5.2f} {a:+12.5f} {b:+12.5f} {rel:>9s} {nn_old:8d} {nn_new:8d} "
                f"{nflip:10d}")
    say("")
    say(f"总用时 {time.time()-t0:.1f}s")
    say("=" * 104)
    with open(os.path.join(HERE, "tier1_labels_control_fineE_log.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    print(f"\n[log] {os.path.join(HERE, 'tier1_labels_control_fineE_log.txt')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
