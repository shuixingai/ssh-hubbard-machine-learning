#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tier2_step0_d3_eps_c_dense.py —— D3：ε_c(λ) 在 0.85–0.99 加密 + **E_F 处迁移率隙**的独立测量
================================================================================================
动机：
  ① Step 0 的 C3 只给了 λ 网格 {0.10,0.30,0.60,0.75,0.90,0.95,0.97,0.99}（0.02 间隔），
     而 `λ_c^loc ∈ (0.95,0.97]` 与 `λ_topo = 0.9165` 都落在这个分辨率以下
     ⇒ 报的是**区间**，且"0.90–0.99 之间 ε_c 怎么走"完全没测。
  ② 主文档 §3.3.12 D 里"扩展区是一圈不含 `E_F=0` 的壳"这条，需要一个**独立于环谱**的量化：
     用 Lyapunov 扩展窗口直接量"`E_F` 附近有多宽的窗口内没有扩展态"
     = `Δ_win = (最靠内的正能扩展段下界) − (最靠内的负能扩展段上界)`
     ⇒ 与 C4 的环谱 `Δ_sp`（HOMO–LUMO）对照。

做法（**口径完全照抄 C3，不另立**）：
  直接 import 上游引擎 `aa_ssh_lyap_engine`（纯 numpy）；α = golden（无理）、φ = 0、v/w = 0.7、w = 1；
  两 N 标度 N₁ = 8000、N₂ = 96000；`r = γ(N₂)/γ(N₁) < 0.35` 判扩展；稳健段 `min_run = 3`；
  ε_c = 稳健扩展区的上界（段中点口径 `st["hi"]`）。

输出：`tier2_step0_d3_eps_c_dense.npz` + 同名 log。
用法：
  python tier2_step0_d3_eps_c_dense.py                       # 默认 0.85–0.99 步长 0.005
  python tier2_step0_d3_eps_c_dense.py --dlam 0.01 --nE 483  # 改网格
  python tier2_step0_d3_eps_c_dense.py --N2 384000           # 加大长度（更贵）
"""

import argparse
import os
import sys
import time

import numpy as np

try:
    if sys.stdout.encoding and sys.stdout.encoding.lower().replace("-", "") != "utf8":
        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, r"C:\Users\32493\Desktop\data_creation\aa_ssh")
import aa_ssh_lyap_engine as eng        # noqa: E402  ★ 上游只读引擎，零口径漂移

W, V = 1.0, 0.7
NPZ_FINAL = r"C:\Users\32493\Desktop\data_creation\aa_ssh\tier2_step0_data_20261012.npz"
# ⚠️ 日志与 npz 的名字**带参数指纹**（v27 纪律：否则后一次运行会静默覆盖前一次的数据）。
_LOGF = None


def say(msg=""):
    print(msg)
    if _LOGF is not None:
        _LOGF.write(msg + "\n")
        _LOGF.flush()


def _open_logs(a):
    """按参数生成指纹化的日志/npz 文件名（避免互相覆盖）。"""
    global _LOGF
    tag = (f"lam{a.lam_lo}-{a.lam_hi}_d{a.dlam}_e{a.e_max}_nE{a.nE}"
           f"_N{a.N1//1000}k{a.N2//1000}k" + ("_nescan" if a.ne_scan else ""))
    log = os.path.join(HERE, f"tier2_step0_d3_eps_c_dense_log_{tag}.txt")
    npz = os.path.join(HERE, f"tier2_step0_d3_eps_c_dense_{tag}.npz")
    _LOGF = open(log, "w", encoding="utf-8")
    return log, npz


def shell_edges(segs):
    """扩展窗口在 E=0 两侧最近的两条边界 ⇒ E_F 处"无扩展态窗口"的宽度。

    返回 (inner_pos, outer_neg, delta_win)：
      inner_pos = min{ s.lo : s.lo > 0 }   （最靠内的**正能**扩展段下界）
      outer_neg = max{ s.hi : s.hi < 0 }   （最靠内的**负能**扩展段上界）
      delta_win = inner_pos − outer_neg    （该窗口内没有扩展态 ⇒ 半满处的迁移率隙）
    """
    pos = [s[0] for s in segs if s[0] > 0.0]
    neg = [s[1] for s in segs if s[1] < 0.0]
    ip = float(min(pos)) if pos else np.nan
    on = float(max(neg)) if neg else np.nan
    dw = ip - on if (pos and neg) else np.nan
    return ip, on, dw


def ne_scan(a):
    """★ 分辨率审计：固定 λ，改变 nE（= 改变 dE），看 ε_c / nseg / cover / 内缘如何漂移。

    动机：D3 的两次运行（nE=241, E∈[−2.2,2.2] vs nE=481, E∈[−0.5,0.5]）给出不同的 ε_c(0.90)
    （0.1008 vs 0.1448）⇒ **必须判断主标签 ε_c 是否 E-网格相关**。
    `window_stats` 的稳健段要求 ≥ `min_run` 个点 ⇒ 窗口宽度 ≥ `(min_run−1)·dE`，
    所以**加密 E 只能让更多窄窗口"活下来"** ⇒ `ε_c = sup(段上界)` 有**系统性上漂**的风险。
    """
    say("=" * 96)
    say("[D3-NE] E 网格分辨率审计：λ 固定、nE 变，看 ε_c 是否收敛")
    say("=" * 96)
    lams = [0.90, 0.95, 0.98]
    nes = [121, 241, 481, 961, 1921]
    say("")
    say("   λ     nE     dE          ε_c        nseg  cover    inner_pos  γ_min(N₂)")
    res = {}
    for lam in lams:
        for nE in nes:
            EF = np.linspace(-a.e_max, a.e_max, nE)
            seq = eng.w_seq(a.N2, W, float(lam), eng.ALPHA_G, 0.0)
            g1, g2, r, lab = eng.classify(EF, seq, V, a.N1, a.N2)
            st = eng.window_stats(EF, lab)
            ip, on, dw = shell_edges(st["segs"])
            ec = st["hi"] if st["found"] else np.nan
            res[(lam, nE)] = (ec, st["nseg"], st["cover"], ip)
            say(f"  {lam:.2f}  {nE:5d}  {EF[1]-EF[0]:.5f}  {ec:+.6f}  "
                f"{st['nseg']:4d}  {st['cover']:.3f}   {ip:+.5f}   {g2.min():.3e}")
    say("")
    say("  [判读] 若 ε_c 随 nE 单调上漂且不收敛 ⇒ **主标签 ε_c 不是 E-分辨率无关量**，")
    say("         必须改成固定物理 dE / 取极限 / 换定义（详见主文档 §3.3.13 E）。")
    return res


def policy_scan(a):
    """★ 分辨率政策评估：打印稳健段**宽度分布**，以及"窗口宽度 ≥ δE_min"口径下的 ε_c(δE_min)。

    用途 = 决定主文档 §3.3.13 E(6) 的三选一：
      政策 A：把稳健段判据从"≥ min_run 个网格点"改成"宽度 ≥ 固定物理量 δE_min"
              ⇒ ε_c 按构造与 dE 无关（但**必须 dE ≪ δE_min**，否则判据退化）。
      政策 B：保留现定义，只报 ε_c(dE) 曲线 + 收敛判据（不加新超参，但标签不是一个数）。
      政策 C：换定义（如 DOS 加权边界 / 盒维数 / Avila 精确迁移率边 / **内缘 Δ_win**）。
    """
    say("=" * 96)
    say("[D3-POLICY] 稳健段宽度分布 + 固定物理宽度口径的 ε_c（决定分辨率政策）")
    say("=" * 96)
    lams = [0.90, 0.95, 0.98, 0.991]
    deltas = [0.002, 0.005, 0.01, 0.02]
    for lam in lams:
        EF = np.linspace(-a.e_max, a.e_max, a.nE)
        dE = float(EF[1] - EF[0])
        seq = eng.w_seq(a.N2, W, float(lam), eng.ALPHA_G, 0.0)
        g1, g2, r, lab = eng.classify(EF, seq, V, a.N1, a.N2)
        st = eng.window_stats(EF, lab)
        pos = [tuple(s) for s in st["segs"] if s[0] > 0.0]      # 正能侧的段
        say("")
        say(f"  λ={lam:.3f}   dE={dE:.5f}   nseg(全部)={st['nseg']}   正能侧段数={len(pos)}"
            f"   cover(全部)={st['cover']:.3f}")
        say("    正能段 [lo, hi]        宽度      点数(dE 单位)")
        for s in sorted(pos, key=lambda x: x[1]):
            say(f"    [{s[0]:+.5f}, {s[1]:+.5f}]   {s[1]-s[0]:.5f}   "
                f"{int(round((s[1]-s[0])/dE))+1:5d}")
        ip, on, dw = shell_edges(st["segs"])
        say(f"    内缘 inner_pos={ip:+.5f}  外缘(=现行 ε_c)={st['hi'] if st['found'] else np.nan:+.5f}"
            f"  Δ_win={dw:.5f}")
        for dmin in deltas:
            keep = [s for s in pos if (s[1] - s[0]) >= dmin - 1e-12]
            ec = (max(s[1] for s in keep) + 0.5 * dE) if keep else np.nan
            say(f"    δE_min={dmin:.3f} (需 {(dmin/dE):5.1f} 点) ⇒ ε_c={ec:+.6f}"
                f"   保留段数={len(keep)}")
    say("")
    say("  [判读] 政策 A 要能成立，必须 **dE ≪ δE_min**（否则『宽度≥δE_min』退化为『≥2 点』）；")
    say("         若某 λ 在不同 δE_min 下 ε_c 明显不同 ⇒ 该 λ 的『外缘』本身是分形主导的，")
    say("         此时更该考虑政策 C（换成**内缘 / Δ_win** 这类『宽特征』当标签）。")
    return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam-lo", type=float, default=0.85)
    ap.add_argument("--lam-hi", type=float, default=0.99)
    ap.add_argument("--dlam", type=float, default=0.005)
    ap.add_argument("--nE", type=int, default=241)
    ap.add_argument("--N1", type=int, default=8000)
    ap.add_argument("--N2", type=int, default=96000)
    ap.add_argument("--e-max", type=float, default=2.2)
    ap.add_argument("--ne-scan", action="store_true",
                    help="只做 E 网格分辨率审计（λ=0.90/0.95/0.98 × nE=121…1921）")
    ap.add_argument("--policy-scan", action="store_true",
                    help="只做分辨率政策评估（稳健段宽度分布 + 固定 δE_min 口径的 ε_c）")
    a = ap.parse_args()
    LOG, NPZ_OUT = _open_logs(a)

    if a.policy_scan:
        say(f"Python: {sys.executable}")
        say(f"引擎:    aa_ssh_lyap_engine（直接 import）；N₁={a.N1}，N₂={a.N2}，"
            f"E∈[{-a.e_max},{a.e_max}] nE={a.nE}，α=golden，参数指纹={os.path.basename(LOG)}")
        policy_scan(a)
        say("")
        say(f"日志: {LOG}")
        _LOGF.close()
        return

    if a.ne_scan:
        say(f"Python: {sys.executable}")
        say(f"引擎:    aa_ssh_lyap_engine（直接 import）；N₁={a.N1}，N₂={a.N2}，"
            f"E∈[{-a.e_max},{a.e_max}]，α=golden")
        ne_scan(a)
        say("")
        say(f"日志: {LOG}")
        _LOGF.close()
        return

    lams = np.round(np.arange(a.lam_lo, a.lam_hi + 1e-12, a.dlam), 6)
    EF = np.linspace(-a.e_max, a.e_max, a.nE)
    t_all = time.time()
    say(f"Python: {sys.executable}")
    say(f"numpy:  {np.__version__}")
    say(f"引擎:    aa_ssh_lyap_engine（直接 import）")
    say(f"参数:    v/w={V}/{W}，α=golden={eng.ALPHA_G}，φ=0，N₁={a.N1}，N₂={a.N2}，"
        f"E∈[{-a.e_max},{a.e_max}] nE={a.nE}，min_run={eng.DEFAULT_MIN_RUN}，"
        f"thr={eng.DEFAULT_THR}")
    say(f"λ 网格:  {a.lam_lo} … {a.lam_hi} 步长 {a.dlam}（{len(lams)} 点）")
    say("=" * 96)
    say("D3：ε_c(λ) 加密 + E_F 处迁移率隙 Δ_win（独立于环谱）")
    say("=" * 96)
    say("")
    say("   λ       ε_c        cover    nseg   inner_pos  outer_neg  Δ_win    "
        "γ_min(N₂)    耗时")
    eps_c = np.full(len(lams), np.nan)
    cover = np.zeros(len(lams))
    nseg = np.zeros(len(lams), dtype=int)
    ipos = np.full(len(lams), np.nan)
    oneg = np.full(len(lams), np.nan)
    dwin = np.full(len(lams), np.nan)
    gmin = np.zeros(len(lams))
    for il, lam in enumerate(lams):
        t0 = time.time()
        seq = eng.w_seq(a.N2, W, float(lam), eng.ALPHA_G, 0.0)
        g1, g2, r, lab = eng.classify(EF, seq, V, a.N1, a.N2)
        st = eng.window_stats(EF, lab)
        nseg[il] = st["nseg"]
        cover[il] = st["cover"]
        gmin[il] = float(g2.min())
        segs = st["segs"]
        ipos[il], oneg[il], dwin[il] = shell_edges(segs)
        if st["found"]:
            eps_c[il] = st["hi"]
        say(f"  {lam:.3f}  {eps_c[il]:+.6f}  {cover[il]:6.3f}  {nseg[il]:4d}   "
            f"{ipos[il]:+.5f}   {oneg[il]:+.5f}   {dwin[il]:.5f}  "
            f"{gmin[il]:.3e}  [{time.time()-t0:.1f}s]")
    say("")
    say("  [判读]")
    say("   * ε_c = 扩展窗口上界（段中点口径 `hi`）；nan = 无稳健扩展段（全局域）")
    say("   * Δ_win = E_F 附近没有扩展态的能量窗口宽度 ⇒ 应与 C4 的环谱 Δ_sp（HOMO−LUMO）同量级")
    say("   * λ_c^loc 的下界 = 最后一个 nseg>0 的 λ（本网格分辨率）")
    nz = [float(lams[i]) for i in range(len(lams)) if nseg[i] > 0]
    say(f"   ⇒ 本网格上最后一个有扩展段的 λ = {max(nz) if nz else 'none'}"
        f"；第一个全无的 λ = "
        f"{min([float(lams[i]) for i in range(len(lams)) if nseg[i] == 0], default='none')}")
    # 与 C4 的环谱 Δ_sp 对照
    try:
        d = np.load(NPZ_FINAL, allow_pickle=True)
        ds, mnc, ml = d["C4_Delta_sp"], d["meta_Ncell"], d["meta_lam"]
        say("")
        say("  [与 C4 环谱对照] Δ_sp（HOMO−LUMO，环谱）vs Δ_win（Lyapunov，本脚本）")
        say("     λ       Δ_sp(N_cell=99)   Δ_win(Lyapunov)   比值")
        for i, lam in enumerate(lams):
            j = int(np.argmin(np.abs(ml - lam)))
            if abs(ml[j] - lam) < 1e-9:
                say(f"    {lam:.3f}   {ds[2, j]:+.6f}          {dwin[i]:.6f}       "
                    f"{dwin[i]/ds[2, j] if ds[2, j] else np.nan:.3f}")
        d.close()
    except Exception as exc:
        say(f"  （C4 对照跳过：{type(exc).__name__}: {exc}）")
    np.savez_compressed(NPZ_OUT,
                        D3_lam=lams, D3_eps_c=eps_c, D3_cover=cover, D3_nseg=nseg,
                        D3_inner_pos=ipos, D3_outer_neg=oneg, D3_delta_win=dwin,
                        D3_gamma_min=gmin, D3_Egrid=EF,
                        meta_N1=np.float64(a.N1), meta_N2=np.float64(a.N2),
                        meta_nE=np.int64(a.nE), meta_alpha=np.float64(eng.ALPHA_G),
                        meta_v=np.float64(V), meta_w=np.float64(W),
                        meta_note=np.array(
                            "D3 只读诊断：直接 import aa_ssh_lyap_engine（与 C3 同口径）"))
    say("")
    say(f"已保存: {NPZ_OUT}")
    say(f"总耗时 {time.time()-t_all:.1f}s；日志: {LOG}")
    _LOGF.close()


if __name__ == "__main__":
    main()
