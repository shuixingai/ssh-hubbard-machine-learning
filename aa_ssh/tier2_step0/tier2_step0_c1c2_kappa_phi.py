#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tier2_step0_c1c2_kappa_phi.py —— Tier-2 Step 0 计算项 C1 + C2
==============================================================
C1: 环上单粒子矩阵 T(φ,κ) + 半满 E_GS + P1 周期性闸门（先做；不过则不跑 C2）
C2: δE_κφ 自对偶点扫描（粗网格找 E_GS 最小点 → 三种 d 的分子/分母/比值）

约定（照抄 brief_tier2_step0_20261012.md §2.1/§5，不另立、不"改进"）：
- 0-based 格点；L 偶；N_cell = L/2；site 2n = a_n, site 2n+1 = b_n
- bond i 连接格点 i 与 i+1；bond 2n = v（胞内）；bond 2n+1 = w_n（胞间），n = 0..N_cell-2
- 环版键长 L：wrap 键 bond L-1 = w_boundary = w_{N_cell-1} = w(1+λcos(2πα(N_cell−1)+φ))
  （逐键复刻 ssh_model._tbc_hopping_amplitudes 的**文档**口径：hoppings(L-1) + [w_boundary]，
    即环上胞间键 = [w_0, …, w_{N_cell-1}] 完整一个周期，无接缝）
  ★ 2026-10-12 修正：ssh_model.py:221 原为 wn[ncell]（= w_0，接缝），本轮已修为 wn[ncell-1]；
    本脚本与 tier2_step0_c4c5_baseline.py 的同一处口径同步修正。
    旧口径（wrap=w_0）保留为对照实验 ring_T_wrap0_legacy（见下）。
- w_n = w(1+λcos(2παn+φ))；v/w = 0.7；能量单位 w = 1
- α = p/N_cell，p = 最接近 golden·N_cell 的互质整数（golden = 0.6180339887498949）
- 通量：T[i,(i+1)%L] = -t_i·e^{+iκ/L}，T[(i+1)%L,i] = -t_i·e^{-iκ/L}（每键 κ/L，绕环累计 κ）
- U=0 半满基态（自旋二重简并）：E_GS = 2·Σ最小的 N_cell 个本征值，N_p = L = 2·N_cell

λ=0 解析对账：均匀环谱 E = ±√(v²+w²+2vw·cos(2πm/L))，m = 0..N_cell-1。
闸门（简报 §9）：C1 周期性 maxdev > 1e-6 ⇒ 打印 STOP 并退出（数据仍保存）。

输出（中间 npz，最终由 assemble 脚本合并）：
  C1_T_eigs             object (3,7)   φ=0,κ=0 的环谱（升序，长度 L）
  C1_periodicity_maxdev (7,)           max over N_cell×{0,π/3,2π/3}
  C1_dev_wrap_legacy    (3,7)          对照：修正前口径 wrap=w_0（接缝环）的同一 maxdev
  C1_ptp_phi/C1_ptp_kappa (3,7)        E_GS 在 φ / κ 网格上的峰峰值（C2 可分辨性依据）
  C2_dEkphi / C2_num / C2_den  (7,3,3)  [λ, N_cell, d]，d∈{π/20,π/40,π/80}
  C2_phi0 / C2_kappa0          (7,3)
  C2_ulp                (7,3)          E₀ 的 ulp（该行噪声底）；C2_n_zero_den (7,3) int
  meta_*（alpha 为有理逼近 p/N_cell）
"""

import sys
import time
from math import gcd

import numpy as np

# Windows 控制台常为 GBK（cp936）：个别符号（⇒、≥…）无法编码会让脚本在 print 处崩掉。
# 保留控制台原生编码（中文照常显示），只把无法编码的字符替换掉，避免中途崩溃。
try:
    if sys.stdout.encoding and sys.stdout.encoding.lower().replace("-", "") != "utf8":
        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")
except Exception:
    pass

# ── 常数（简报写死）────────────────────────────────────────────────
W = 1.0
V = 0.7                        # v/w = 0.7, w = 1
GOLDEN = 0.6180339887498949    # 1/golden ratio
LAMS = [0.30, 0.60, 0.75, 0.90, 0.95, 0.97, 0.99]
NCELLS = [17, 41, 99]          # L = 34, 82, 198
PHI_CHECKS = [0.0, np.pi / 3, 2 * np.pi / 3]
DS = [np.pi / 20, np.pi / 40, np.pi / 80]

OUT_DIR = r"C:\Users\32493\Desktop\data_creation\aa_ssh\tier2_step0"
NPZ_OUT = OUT_DIR + r"\tier2_step0_c1c2.npz"


# ── 模型（逐键复刻 ssh_model.py 的约定）──────────────────────────
def alpha_p(Nc):
    """p = 最接近 golden·Nc 的互质整数（1 ≤ p < Nc）。"""
    target = GOLDEN * Nc
    p0 = int(round(target))
    for dd in range(0, Nc):
        cands = {p0} if dd == 0 else {p0 - dd, p0 + dd}
        for c in sorted(cands):
            if 1 <= c < Nc and gcd(c, Nc) == 1:
                return c
    raise RuntimeError("找不到互质 p（不应发生）")


def ring_hoppings(L, lam, alpha, phi):
    """环版 L 个键 t[0..L-1]：t[i] 连接格点 i 与 (i+1)%L。

    t[2n] = v（胞内）；t[2n+1] = w_n（胞间，n=0..N_cell-2）；
    wrap 键 t[L-1] = w_boundary = w_{N_cell-1} ⇒ 环上胞间键共 N_cell 个 = 完整一个周期。
    （ssh_model._tbc_hopping_amplitudes 的文档口径，2026-10-12 起代码亦已一致。）

    ★ 注意 Q = 2πα·N_cell = 2πp（α = p/N_cell）⇒ "继续序列的下一个值"在本格里
    恰好等于 w_{N_cell-1}（n = N_cell−1），而不是 w_0。旧口径取 w(1+λcos(Q+φ))
    = w_0 会把 w_{N_cell-1} 丢掉、让 w_0 重复，环上出现接缝 ⇒ E_GS(φ) 的
    2π/N_cell 周期性被破坏（对照实验 ring_T_wrap0_legacy）。
    """
    Nc = L // 2
    t = np.empty(L, dtype=np.float64)
    t[0::2] = V
    wn = W * (1.0 + lam * np.cos(2.0 * np.pi * alpha * np.arange(Nc) + phi))
    t[1:L - 1:2] = wn[:Nc - 1]          # bonds 1,3,…,L-3 → w_0..w_{Nc-2}
    t[L - 1] = wn[Nc - 1]               # bond L-1 → w_{Nc-1}（完整周期，无接缝）
    return t


def ring_T(L, lam, alpha, phi, kappa=0.0):
    """单粒子环矩阵（复 Hermitian）。定向：i → (i+1)%L 的跃迁相位 +κ/L。"""
    t = ring_hoppings(L, lam, alpha, phi)
    T = np.zeros((L, L), dtype=np.complex128)
    e = np.exp(1j * kappa / L)
    idx = np.arange(L - 1)
    T[idx, idx + 1] = -t[:L - 1] * e
    T[idx + 1, idx] = -t[:L - 1] * np.conj(e)
    T[L - 1, 0] = -t[L - 1] * e
    T[0, L - 1] = -t[L - 1] * np.conj(e)
    return T


def eps_sorted(L, lam, alpha, phi, kappa=0.0):
    """环矩阵本征值（升序）。"""
    return np.linalg.eigvalsh(ring_T(L, lam, alpha, phi, kappa))


def ring_T_wrap0_legacy(L, lam, alpha, phi, kappa=0.0):
    """★对照实验专用（非主线口径，只用于 P1 破缺机制诊断，不进任何主线结论）：
    wrap 键取 w_0 = w(1+λcos(2πα·N_cell+φ))，即 **2026-10-12 修正前** ssh_model.py:221
    的代码口径（环上胞间键 = [w_0, …, w_{N_cell-2}, w_0]，w_{N_cell-1} 缺席、w_0 重复）。
    其余约定与 ring_T 完全一致。
    """
    Nc = L // 2
    wn = W * (1.0 + lam * np.cos(2.0 * np.pi * alpha * np.arange(Nc) + phi))
    t = np.empty(L, dtype=np.float64)
    t[0::2] = V
    t[1:L - 1:2] = wn[:Nc - 1]
    t[L - 1] = W * (1.0 + lam * np.cos(2.0 * np.pi * alpha * Nc + phi))   # = w_0
    T = np.zeros((L, L), dtype=np.complex128)
    e = np.exp(1j * kappa / L)
    idx = np.arange(L - 1)
    T[idx, idx + 1] = -t[:L - 1] * e
    T[idx + 1, idx] = -t[:L - 1] * np.conj(e)
    T[L - 1, 0] = -t[L - 1] * e
    T[0, L - 1] = -t[L - 1] * np.conj(e)
    return T


def E_gs_of(eps):
    """U=0 半满基态能量：自旋二重简并 ⇒ E_GS = 2·Σ最小 N_cell 个本征值。"""
    Nc = eps.size // 2
    return 2.0 * float(eps[:Nc].sum())


# ── λ=0 解析对账（自检）──────────────────────────────────────────
def check_lam0():
    """λ=0 均匀环 vs 解析谱 ±√(v²+w²+2vw·cos(2πm/N_cell))。

    Bloch：N_cell 个胞，每胞一个动量 k_m = 2πm/N_cell（m=0..N_cell-1），
    胞内键 v、胞间键 w（wrap = w，均匀）⇒ E(k) = ±|v + w·e^{ik}|。
    """
    devs = []
    for Nc in NCELLS:
        L = 2 * Nc
        num = eps_sorted(L, 0.0, 0.5, 0.0, 0.0)     # λ=0 时 α 无关，取 1/2 无妨
        k = 2.0 * np.pi * np.arange(Nc) / Nc
        ana = np.sort(np.concatenate([np.sqrt(V * V + W * W + 2 * V * W * np.cos(k)),
                                      -np.sqrt(V * V + W * W + 2 * V * W * np.cos(k))]))
        devs.append(float(np.abs(num - ana).max()))
    return max(devs)


# ── C1 ────────────────────────────────────────────────────────────
def run_c1():
    """C1：环谱 + P1 周期性验证 + 机制对照实验。

    输出（含简报 §9 要求的"原始 E_GS(φ,κ) 数据"）：
    - Teigs          (3,7) object   φ=0,κ=0 环谱（升序）
    - dev_table      (3,7,3)        |E_GS(φ+2π/N_cell)−E_GS(φ)|，[N_cell, λ, φ_check]
    - maxdev         (7,)           上面按 (N_cell,φ) 取 max
    - egs_phi        (3,7,64)       E_GS(φ) 曲线（κ=0，φ∈[0,2π) 64 点）= egs_grid 的 κ=0 切片
    - egs_grid       (3,7,64,33)    E_GS(φ,κ) 粗网格（φ∈[0,2π) 64 点、κ∈[0,2π) 33 点）
                                     ——P1 成立时 φ 只需扫一个周期；本数据仍全程交付
    - dev_wrap_legacy (3,7)         对照：wrap 键改用修正前的 w_0（接缝环）后的
                                     周期性 maxdev ⇒ 诊断 P1 是否由 wrap 约定决定
    - dev_lam0       (3,)           λ=0 的周期性 maxdev（应精确为 0，实现自检）
    """
    n_lam, n_Nc = len(LAMS), len(NCELLS)
    Teigs = np.empty((n_Nc, n_lam), dtype=object)
    dev_table = np.zeros((n_Nc, n_lam, len(PHI_CHECKS)))
    maxdev = np.zeros(n_lam)
    phi_grid = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
    kappa_grid = np.linspace(0.0, 2 * np.pi, 33, endpoint=False)
    egs_grid = np.zeros((n_Nc, n_lam, 64, 33))
    dev_wrap_legacy = np.zeros((n_Nc, n_lam))
    dev_lam0 = np.zeros(n_Nc)

    print("=" * 72)
    print("C1：E_GS(φ,κ) 环谱 + P1 周期性验证（κ=0；φ ∈ {0, π/3, 2π/3}）")
    print("=" * 72)
    for iN, Nc in enumerate(NCELLS):
        L = 2 * Nc
        p = alpha_p(Nc)
        alpha = p / Nc
        print(f"\nN_cell={Nc} (L={L}), p={p}, α=p/N_cell={alpha:.10f}")
        for il, lam in enumerate(LAMS):
            t0 = time.time()
            e0 = eps_sorted(L, lam, alpha, 0.0, 0.0)
            Teigs[iN, il] = e0
            dev = 0.0
            for ip, phi0 in enumerate(PHI_CHECKS):
                ea = E_gs_of(eps_sorted(L, lam, alpha, phi0, 0.0))
                eb = E_gs_of(eps_sorted(L, lam, alpha, phi0 + 2 * np.pi / Nc, 0.0))
                dev_table[iN, il, ip] = abs(ea - eb)
                dev = max(dev, abs(ea - eb))
            maxdev[il] = max(maxdev[il], dev)
            # E_GS(φ,κ) 粗网格（κ=0 切片即 E_GS(φ) 曲线）
            for ik, ka in enumerate(kappa_grid):
                for ip, ph in enumerate(phi_grid):
                    egs_grid[iN, il, ip, ik] = E_gs_of(
                        eps_sorted(L, lam, alpha, ph, ka))
            # 对照：wrap = w_0（2026-10-12 修正前的代码口径，环上有接缝）下的周期性
            d_leg = 0.0
            for phi0 in PHI_CHECKS:
                ea = E_gs_of(np.linalg.eigvalsh(
                    ring_T_wrap0_legacy(L, lam, alpha, phi0, 0.0)))
                eb = E_gs_of(np.linalg.eigvalsh(
                    ring_T_wrap0_legacy(L, lam, alpha, phi0 + 2 * np.pi / Nc, 0.0)))
                d_leg = max(d_leg, abs(ea - eb))
            dev_wrap_legacy[iN, il] = d_leg
            print(f"  λ={lam:.2f}  E_GS(0,0)={E_gs_of(e0):.12f}  "
                  f"maxdev={dev:.3e}  wrap0_legacy={d_leg:.3e}  [{time.time()-t0:.1f}s]")
        # λ=0 自检：E_GS(φ) 应与 φ 无关
        d0 = 0.0
        for phi0 in PHI_CHECKS:
            ea = E_gs_of(eps_sorted(L, 0.0, alpha, phi0, 0.0))
            eb = E_gs_of(eps_sorted(L, 0.0, alpha, phi0 + 2 * np.pi / Nc, 0.0))
            d0 = max(d0, abs(ea - eb))
        dev_lam0[iN] = d0
        print(f"  [自检] λ=0: maxdev = {d0:.3e}（应≈0）")
    print("\nC1 周期性 maxdev（按 λ，主线 wrap = w_{N_cell-1} 完整周期环）：")
    for il, lam in enumerate(LAMS):
        print(f"  λ={lam:.2f}  {maxdev[il]:.3e}")
    print("\n对照实验（wrap = w_0，修正前口径/接缝环）maxdev：")
    for il, lam in enumerate(LAMS):
        print(f"  λ={lam:.2f}  " +
              "  ".join(f"N{NCELLS[iN]}:{dev_wrap_legacy[iN, il]:.2e}"
                        for iN in range(n_Nc)))
    egs_phi = egs_grid[:, :, :, 0].copy()      # κ=0 切片
    # ★ E_GS 对 φ/κ 的敏感度（决定 C2 的 δE 比值能否被双精度分辨）
    print("\nC1 附：E_GS 的 φ/κ 敏感度（解释 C2 可分辨性）")
    print("   ptp_phi  = 64 点 φ 网格上 E_GS 峰峰值（κ=0）")
    print("   ptp_kap  = 33 点 κ 网格上 E_GS 峰峰值（φ=0）")
    ptp_phi = np.zeros((n_Nc, n_lam))
    ptp_kap = np.zeros((n_Nc, n_lam))
    for iN, Nc in enumerate(NCELLS):
        for il, lam in enumerate(LAMS):
            ptp_phi[iN, il] = float(np.ptp(egs_phi[iN, il]))
            ptp_kap[iN, il] = float(np.ptp(egs_grid[iN, il, 0, :]))
            print(f"  N_cell={Nc:2d} λ={lam:.2f}  ptp_phi={ptp_phi[iN, il]:.3e}"
                  f"  ptp_kap={ptp_kap[iN, il]:.3e}")
    return (Teigs, dev_table, maxdev, egs_phi, phi_grid,
            egs_grid, dev_wrap_legacy, dev_lam0, ptp_phi, ptp_kap)


# ── C2 ────────────────────────────────────────────────────────────
def find_gs_min(L, lam, alpha, n_phi=17, n_kap=33, n_ref=2):
    """粗网格 + 两轮局部细化，找 E_GS(φ,κ) 最小点。

    φ 方向只扫一个周期 [0, 2π/N_cell)——依据 P1（C1 已验证：
    E_GS(φ) 以 2π/N_cell 为精确周期，环上其余周期与之等价）。
    κ 方向周期 2π（穿环通量，规范等价），扫 [0, 2π)。
    最终精度：φ ~ 2π/(N_cell·17·16)，κ ~ 2π/33/16 ≈ 0.012。
    """
    Nc = L // 2
    phis = np.linspace(0.0, 2 * np.pi / Nc, n_phi, endpoint=False)
    kaps = np.linspace(0.0, 2 * np.pi, n_kap, endpoint=False)
    best_e, best_ph, best_ka = np.inf, 0.0, 0.0
    for ka in kaps:
        for ph in phis:
            e = E_gs_of(eps_sorted(L, lam, alpha, ph, ka))
            if e < best_e:
                best_e, best_ph, best_ka = e, ph, ka
    ph0, ka0, e0 = best_ph, best_ka, best_e
    hph = (2 * np.pi / Nc) / n_phi
    hka = (2 * np.pi) / n_kap
    for _ in range(n_ref):
        cand = (np.inf, ph0, ka0)
        for dp in np.linspace(-hph, hph, 5):
            for dk in np.linspace(-hka, hka, 5):
                e = E_gs_of(eps_sorted(L, lam, alpha, ph0 + dp, ka0 + dk))
                if e < cand[0]:
                    cand = (e, ph0 + dp, ka0 + dk)
        e0, ph0, ka0 = cand
        hph /= 4.0
        hka /= 4.0
    return ph0, ka0, e0


def run_c2():
    n_lam, n_Nc, n_d = len(LAMS), len(NCELLS), len(DS)
    num = np.zeros((n_lam, n_Nc, n_d))
    den = np.zeros((n_lam, n_Nc, n_d))
    ratio = np.full((n_lam, n_Nc, n_d), np.nan)
    phi0s = np.zeros((n_lam, n_Nc))
    kap0s = np.zeros((n_lam, n_Nc))
    ulp = np.zeros((n_lam, n_Nc))          # E0 的 ulp = 该行的机器精度噪声底
    n_zero = np.zeros((n_lam, n_Nc), dtype=int)   # 分母恰为 0 的 d 个数
    print("\n" + "=" * 72)
    print("C2：δE_κφ 自对偶点扫描（(φ₀,κ₀) = E_GS 最小点；d ∈ {π/20, π/40, π/80}）")
    print("=" * 72)
    for il, lam in enumerate(LAMS):
        for iN, Nc in enumerate(NCELLS):
            L = 2 * Nc
            p = alpha_p(Nc)
            alpha = p / Nc
            t0 = time.time()
            ph0, ka0, e0 = find_gs_min(L, lam, alpha)
            phi0s[il, iN], kap0s[il, iN] = ph0, ka0
            ulp[il, iN] = float(np.spacing(abs(e0)))
            for id_, d in enumerate(DS):
                n_ = E_gs_of(eps_sorted(L, lam, alpha, ph0, ka0 + d)) - e0
                d_ = E_gs_of(eps_sorted(L, lam, alpha, ph0 + d, ka0)) - e0
                num[il, iN, id_] = n_
                den[il, iN, id_] = d_
                if d_ == 0.0:
                    n_zero[il, iN] += 1          # 分母精确为 0 ⇒ 比值无定义（不崩）
                else:
                    ratio[il, iN, id_] = n_ / d_
            print(f"  λ={lam:.2f} N_cell={Nc:2d}  φ₀={ph0:.6f} κ₀={ka0:.6f} "
                  f"E₀={e0:.10f}  "
                  f"δE(d=π/20,π/40,π/80)={ratio[il, iN, 0]:+.6f},{ratio[il, iN, 1]:+.6f},"
                  f"{ratio[il, iN, 2]:+.6f}  [{time.time()-t0:.1f}s]")
    # ★ 可分辨性审计：num/den 是否高于 E0 的 ulp（否则比值是舍入噪声）
    print("\nC2 可分辨性审计（噪声底 = E₀ 的 ulp = np.spacing(|E₀|)）")
    print("   max|num|/ulp 与 max|den|/ulp ≫ 1 才说明该行有物理含义；≤ 个位数即为舍入噪声")
    for il, lam in enumerate(LAMS):
        for iN, Nc in enumerate(NCELLS):
            u = ulp[il, iN]
            rn = np.nanmax(np.abs(num[il, iN])) / u
            rd = np.nanmax(np.abs(den[il, iN])) / u
            flag = ""
            if rd < 10.0:
                flag = "  ← 分母不可分辨（ratio 无效）"
            print(f"  λ={lam:.2f} N_cell={Nc:2d}  ulp={u:.2e}  "
                  f"max|num|/ulp={rn:8.1f}  max|den|/ulp={rd:8.1f}"
                  f"  分母为0的d数={n_zero[il, iN]}{flag}")
    # "最接近 1 的 λ"分析（P2）——仅在分母可分辨时才解释
    print("\nC2 分析：δE_κφ 最接近 1 的 λ（按 N_cell，三种 d 各自报；⚠️ 分母不可分辨时无意义）")
    for id_, d in enumerate(DS):
        print(f"  d = π/{20*2**id_}:")
        for iN, Nc in enumerate(NCELLS):
            vals = ratio[:, iN, id_]
            if np.all(np.isnan(vals)):
                print(f"    N_cell={Nc:2d}: 全为 nan（分母为 0）")
                continue
            il_best = int(np.nanargmin(np.abs(vals - 1.0)))
            print(f"    N_cell={Nc:2d}: 最接近 1 的 λ = {LAMS[il_best]:.2f} "
                  f"(δE = {vals[il_best]:+.6f})")
    return num, den, ratio, phi0s, kap0s, ulp, n_zero


# ── 主流程 ────────────────────────────────────────────────────────
def main():
    t_all = time.time()
    print(f"Python: {sys.executable}")
    print(f"numpy:  {np.__version__}")

    dev0 = check_lam0()
    print(f"\n[自检] λ=0 均匀环 vs 解析谱：max|Δε| = {dev0:.3e} "
          f"({'通过' if dev0 < 1e-10 else '不通过'})")

    (Teigs, dev_table, maxdev, egs_phi, phi_grid,
     egs_grid, dev_wrap_legacy, dev_lam0, ptp_phi, ptp_kap) = run_c1()

    meta = dict(
        meta_lam=np.array(LAMS), meta_Ncell=np.array(NCELLS),
        meta_alpha=np.array([alpha_p(Nc) / Nc for Nc in NCELLS]),
        meta_p=np.array([alpha_p(Nc) for Nc in NCELLS]),
        meta_v=np.float64(V), meta_w=np.float64(W),
        meta_lam0_check=np.float64(dev0),
    )

    def _save(c2):
        """写盘（C1 数据先落盘，C2 结果后补，避免 C2 出错时丢 C1）。"""
        c2 = c2 or (None,) * 7
        (n_, d_, r_, p0_, k0_, u_, z_) = c2
        np.savez(NPZ_OUT,
                 C1_T_eigs=Teigs, C1_periodicity_maxdev=maxdev,
                 C2_num=n_, C2_den=d_, C2_dEkphi=r_,
                 C2_phi0=p0_, C2_kappa0=k0_,
                 C2_ulp=u_, C2_n_zero_den=z_,
                 # 简报 §9.1 要求的"原始 E_GS(φ,κ) 数据" + wrap 口径机制诊断
                 C1_dev_table=dev_table,
                 C1_EGS_phi_curve=egs_phi, C1_phi_grid=phi_grid,
                 C1_EGS_grid=egs_grid,
                 C1_kappa_grid_coarse=np.linspace(0.0, 2 * np.pi, 33, endpoint=False),
                 C1_dev_wrap_legacy=dev_wrap_legacy, C1_dev_lam0=dev_lam0,
                 C1_ptp_phi=ptp_phi, C1_ptp_kappa=ptp_kap,
                 **meta)

    # C1 闸门（简报 §9：>1e-6 停）
    gate = float(maxdev.max())
    print(f"\n[闸门] C1 周期性最大偏差 = {gate:.3e}")
    ok = gate < 1e-6
    if ok:
        print("[闸门] P1 成立（<1e-6）⇒ C2 执行（wrap = w_{N_cell-1} 完整周期环）")
        _save(None)                     # ★ C1 先落盘
        try:
            c2 = run_c2()
        except Exception as exc:        # 任何 C2 异常都不该丢掉 C1
            print(f"[C2 异常] {type(exc).__name__}: {exc}")
            print("           C1 数据已保存；C2_* 记为 None")
            _save(None)
            raise
    else:
        print("[闸门] P1 不成立（>1e-6）⇒ 停止：C2 不执行；C1 原始数据全部保存。")
        c2 = None

    _save(c2)
    print(f"\n已保存: {NPZ_OUT}")
    print(f"总耗时 {time.time()-t_all:.1f}s")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
