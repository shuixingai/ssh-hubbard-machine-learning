#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tier2_step0_d1_phi_kappa_sensitivity.py —— D1 诊断：`E_GS` 对 φ/κ 的敏感度（C2 判据可分辨性的根因）
================================================================================================
**只读诊断，不改任何上游文件**；环矩阵口径**直接 import** `tier2_step0_c1c2_kappa_phi`
（2026-10-12 wrap 修正后的模块）⇒ **零口径漂移**（不另立一份环约定）。

三个问题（都来自主文档 §3.3.12 B 留下的【待校验】）：

  [D1-a] **α 口径**：C2 的 φ 支指数小，是"物理"还是"我们选了有理逼近 / 完整周期环"的产物？
         —— 对照：有理逼近 `α = p/N_cell`（环上恰好一个周期，P1 严格成立）
                    vs **无理** α（golden = 0.6180339887…、1/π）⇒ P1 不成立、φ 必须全程扫。
         若无理 α 下 ptp_φ 变成 O(0.1)、且尺寸无关 ⇒ **C2 可以通过"放弃 P1、全程扫 φ"复活**。
  [D1-b] **λ 加密 + 尺寸/奇偶**：`ptp_κ(λ)` 的峰是否稳健、峰位随 N_cell 与奇偶如何移动。
  [D1-c] **候选诊断量 `g(λ) = −d ln ptp_κ / d N_cell`**：多尺寸拟合 ⇒ 是否尺寸无关。

输出：`tier2_step0_d1_sensitivity.npz`（+ 本脚本所在目录的同名 log）。

用法：python tier2_step0_d1_phi_kappa_sensitivity.py
"""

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
sys.path.insert(0, HERE)
import tier2_step0_c1c2_kappa_phi as base        # noqa: E402  ★ 零口径漂移

GOLDEN = base.GOLDEN
NPZ_OUT = os.path.join(HERE, "tier2_step0_d1_sensitivity.npz")
LOG = os.path.join(HERE, "tier2_step0_d1_sensitivity_log.txt")
_LOGF = open(LOG, "w", encoding="utf-8")


def say(msg=""):
    print(msg)
    _LOGF.write(msg + "\n")
    _LOGF.flush()


def ptp_phi_kap(L, lam, alpha, n_phi=64, n_kap=33):
    """φ / κ 网格上 E_GS 的峰峰值（用 base 的 eps_sorted/E_gs_of）。"""
    eg = np.array([base.E_gs_of(base.eps_sorted(L, lam, alpha, ph, 0.0))
                   for ph in np.linspace(0.0, 2 * np.pi, n_phi, endpoint=False)])
    ek = np.array([base.E_gs_of(base.eps_sorted(L, lam, alpha, 0.0, ka))
                   for ka in np.linspace(0.0, 2 * np.pi, n_kap, endpoint=False)])
    return float(np.ptp(eg)), float(np.ptp(ek))


# ── D1-a：α 口径（有理逼近 / 完整周期  vs  无理）───────────────────
def d1a():
    say("=" * 84)
    say("[D1-a] φ/κ 敏感度的 α 口径依赖：有理逼近（环上恰好一个周期）vs 无理 α")
    say("  ptp_φ = E_GS 在 64 点 φ 网格（[0,2π)）上的峰峰值；ptp_κ 同理（33 点 κ）")
    say("=" * 84)
    LAMS = [0.30, 0.60, 0.90, 0.95]
    NCELLS = [17, 41]
    IRR = [("golden", GOLDEN), ("1/pi", 1.0 / np.pi)]
    out = {}
    for Nc in NCELLS:
        L = 2 * Nc
        p = base.alpha_p(Nc)
        alphas = [(f"rational {p}/{Nc}", p / Nc)] + IRR
        say(f"\n  N_cell={Nc}（L={L}）")
        say("    λ      α              ptp_φ         ptp_κ       ptp_φ/ptp_κ   ulp(E0)")
        for lam in LAMS:
            for name, a in alphas:
                pf, pk = ptp_phi_kap(L, lam, a)
                e0 = base.E_gs_of(base.eps_sorted(L, lam, a, 0.0, 0.0))
                ulp = float(np.spacing(abs(e0)))
                out[(Nc, lam, name)] = (pf, pk, ulp)
                say(f"    {lam:.2f}   {name:<13s} {pf:.4e}   {pk:.4e}   "
                    f"{pf/pk if pk else np.inf:11.3e}   {ulp:.2e}")
    return out


# ── D1-b/c：λ 加密 + 尺寸/奇偶 + g(λ) ────────────────────────────
def d1bc():
    say("")
    say("=" * 84)
    say("[D1-b/c] ptp_κ(λ) 加密扫描（0.80–0.99）+ 尺寸/奇偶 + g(λ) = −d ln ptp_κ/dN_cell")
    say("=" * 84)
    LAMS = np.round(np.arange(0.80, 0.991, 0.01), 4)
    NCELLS = [17, 18, 33, 34, 49, 50, 99]
    PT = np.zeros((len(NCELLS), len(LAMS)))
    PF = np.zeros((len(NCELLS), len(LAMS)))
    for iN, Nc in enumerate(NCELLS):
        L = 2 * Nc
        alpha = base.alpha_p(Nc) / Nc
        for il, lam in enumerate(LAMS):
            # ★ 返回顺序是 (ptp_φ, ptp_κ) —— 别写反（首跑就是把这两个写反了）
            pf_, pk_ = ptp_phi_kap(L, float(lam), alpha)
            PF[iN, il], PT[iN, il] = pf_, pk_
    say("\n  ptp_κ(λ) 表（行 N_cell；奇偶成对：17/18、33/34、49/50，另加 99）")
    say("    λ    " + "".join(f"{n:>10d}" for n in NCELLS))
    for il, lam in enumerate(LAMS):
        say(f"    {lam:.2f} " + "".join(f"{PT[iN, il]:10.2e}" for iN in range(len(NCELLS))))
    say("\n  峰位置（ptp_κ 最大处）：")
    for iN, Nc in enumerate(NCELLS):
        il = int(np.argmax(PT[iN]))
        say(f"    N_cell={Nc:3d}  峰在 λ={LAMS[il]:.2f}  ptp_κ={PT[iN, il]:.3e}"
            f"   （0.80/0.99 端点的值 = {PT[iN,0]:.2e} / {PT[iN,-1]:.2e}）")
    # 端点的奇偶对比
    say("\n  尺寸依赖：λ=0.90 与 λ=0.85 上 ptp_κ 随 N_cell（看奇偶是否分叉）：")
    for lam_t in (0.85, 0.90):
        il = int(np.argmin(np.abs(LAMS - lam_t)))
        say(f"    λ={LAMS[il]:.2f}: " + "  ".join(
            f"N{n}:{PT[iN, il]:.2e}" for iN, n in enumerate(NCELLS)))
    # g(λ)：对 N_cell 与 ln ptp_κ 线性回归（只用 ptp_κ 高于噪声底的 λ）
    say("\n  g(λ) = −d ln ptp_κ / d N_cell（线性回归；只用 ptp_κ > 1e-11 的 λ，"
        "且只用奇数尺寸 17/33/49/99 与偶数尺寸 18/34/50 分别拟合）：")
    say("    λ      g(奇数 N_cell)   R²      g(偶数 N_cell)   R²")
    gtab = {}
    for il, lam in enumerate(LAMS):
        row = []
        for sel in ([0, 2, 4, 6], [1, 3, 5]):
            y = np.log(PT[sel, il])
            x = np.array([NCELLS[i] for i in sel], dtype=float)
            if np.all(PT[sel, il] > 1e-11):
                k, b = np.polyfit(x, y, 1)
                yh = k * x + b
                r2 = 1.0 - ((y - yh) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-300)
                row.append((-k, r2))
            else:
                row.append((np.nan, np.nan))
        gtab[lam] = row
        say(f"    {lam:.2f}   {row[0][0]:14.4f}  {row[0][1]:6.4f}   "
            f"{row[1][0]:14.4f}  {row[1][1]:6.4f}")
    return LAMS, NCELLS, PT, PF, gtab


# ── D1-d：峰位细化（λ_topo = 0.9165 附近）──────────────────────────
def d1d():
    say("")
    say("=" * 84)
    say("[D1-d] 峰位细化：λ ∈ [0.900, 0.930] 步长 0.002（λ_topo = 0.916515）")
    say("=" * 84)
    LAMS = np.round(np.arange(0.900, 0.9301, 0.002), 4)
    NCELLS = [17, 33, 49, 99, 199]
    PT = np.zeros((len(NCELLS), len(LAMS)))
    for iN, Nc in enumerate(NCELLS):
        L = 2 * Nc
        alpha = base.alpha_p(Nc) / Nc
        for il, lam in enumerate(LAMS):
            _, PT[iN, il] = ptp_phi_kap(L, float(lam), alpha)
    say("\n  ptp_κ(λ) 细化表")
    say("    λ      " + "".join(f"{n:>11d}" for n in NCELLS))
    for il, lam in enumerate(LAMS):
        say(f"    {lam:.3f} " + "".join(f"{PT[iN, il]:11.3e}" for iN in range(len(NCELLS))))
    say("\n  峰位（网格 0.002；λ_topo = 0.916515 是解析闭式，不要拿它当拟合目标）：")
    for iN, Nc in enumerate(NCELLS):
        il = int(np.argmax(PT[iN]))
        say(f"    N_cell={Nc:3d}  峰在 λ={LAMS[il]:.3f}  ptp_κ={PT[iN, il]:.3e}")
    say("  ⇒ 若峰值位置随尺寸向 λ_topo 收敛 ⇒ `ptp_κ(λ)` 是拓扑转变的**尺寸无关数值标记**。")
    return LAMS, NCELLS, PT


# ── D1-e：0.0005 细网格把峰位钉到 λ_topo ─────────────────────────
def d1e():
    say("")
    say("=" * 84)
    say("[D1-e] 峰位钉定：步长 0.0005，λ ∈ [0.9135, 0.9195]（N_cell=17 / 99）")
    say("=" * 84)
    LAMS = np.round(np.arange(0.9135, 0.91951, 0.0005), 5)
    NCELLS = [17, 99]
    PT = np.zeros((len(NCELLS), len(LAMS)))
    for iN, Nc in enumerate(NCELLS):
        L = 2 * Nc
        alpha = base.alpha_p(Nc) / Nc
        for il, lam in enumerate(LAMS):
            _, PT[iN, il] = ptp_phi_kap(L, float(lam), alpha)
    say("\n    λ        " + "".join(f"N={n:<12d}" for n in NCELLS))
    for il, lam in enumerate(LAMS):
        star = "  ←峰" if il == int(np.argmax(PT[0])) or il == int(np.argmax(PT[1])) else ""
        say(f"    {lam:.4f}  " + "".join(f"{PT[iN, il]:.6e}  " for iN in range(len(NCELLS)))
            + star)
    say("")
    for iN, Nc in enumerate(NCELLS):
        il = int(np.argmax(PT[iN]))
        lo, hi = LAMS[max(0, il - 1)], LAMS[min(len(LAMS) - 1, il + 1)]
        say(f"    N_cell={Nc:3d}  峰在 λ={LAMS[il]:.4f}（三点夹逼 [{lo:.4f}, {hi:.4f}]）"
            f"  ptp_κ={PT[iN, il]:.6e}")
    say(f"    λ_topo（解析闭式）= {base.W * 0 + float(np.sqrt(1.0 - (2 * base.V / base.W - 1) ** 2)):.6f}")
    say("  ⇒ 峰位与 λ_topo 的距离应 ≲ 0.001（网格 + 峰不对称带来的偏差）；")
    say("     峰形不对称：右侧（平庸侧）下降比左侧快 —— 这是真实结构，不要用抛物线硬拟合。")
    return LAMS, NCELLS, PT


def main():
    t0 = time.time()
    say(f"Python: {sys.executable}")
    say(f"numpy:  {np.__version__}")
    say(f"环口径来自: {base.__file__}（2026-10-12 wrap 修正后）")
    a = d1a()
    LAMS, NCELLS, PT, PF, gtab = d1bc()
    Ld, Nd, PTd = d1d()
    Le, Ne, PTe = d1e()
    np.savez_compressed(NPZ_OUT,
                        D1a_keys=np.array([f"{k[0]}|{k[1]}|{k[2]}" for k in a]),
                        D1a_vals=np.array([a[k] for k in a]),
                        D1b_lam=LAMS, D1b_Ncell=np.array(NCELLS),
                        D1b_ptp_kappa=PT, D1b_ptp_phi=PF,
                        D1c_lam=np.array(list(gtab.keys())),
                        D1c_g_odd=np.array([gtab[k][0][0] for k in gtab]),
                        D1c_r2_odd=np.array([gtab[k][0][1] for k in gtab]),
                        D1c_g_even=np.array([gtab[k][1][0] for k in gtab]),
                        D1c_r2_even=np.array([gtab[k][1][1] for k in gtab]),
                        D1d_lam=Ld, D1d_Ncell=np.array(Nd), D1d_ptp_kappa=PTd,
                        D1e_lam=Le, D1e_Ncell=np.array(Ne), D1e_ptp_kappa=PTe,
                        meta_note=np.array(
                            "D1 只读诊断；环口径 import 自 tier2_step0_c1c2_kappa_phi"))
    say("")
    say(f"已保存: {NPZ_OUT}")
    say(f"总耗时 {time.time()-t0:.1f}s；日志: {LOG}")
    _LOGF.close()


if __name__ == "__main__":
    main()
