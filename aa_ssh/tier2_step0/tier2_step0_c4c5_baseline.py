#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tier2_step0_c4c5_baseline.py —— Tier-2 Step 0 计算项 C4 + C5（U=0 四件套基线）
================================================================================
C4：电荷隙 Δ_c 与单粒子谱基线
- 单粒子侧（环，φ=0,κ=0；谱直接取自 C1 的 C1_T_eigs，不重算）：
  Δ_sp = ε_{N_cell+1} − ε_{N_cell}（1-based 口径 = 0-based eps[Nc]−eps[Nc−1]）
  E_max = ε_L（最大本征值）、E_min = ε_1、DOS(E≈0) = |ε|<0.05 的能级数 / L
- 多体侧（U=0、自旋二重简并填法，简报 §5 C4）：
  E_GS(N_p)   = 2·Σ_{m=1..N_cell} ε_m                        （半满，N_p = L）
  E_GS(N_p+1) = E_GS(N_p) + ε_{N_cell+1}                     （下一个空间能级填 1 个自旋）
  E_GS(N_p−1) = E_GS(N_p) − ε_{N_cell}                       （最高占据能级移走 1 个自旋）
  Δ_c = E_GS(N_p+1) + E_GS(N_p−1) − 2·E_GS(N_p)  ⇒ 应与 Δ_sp 机器精度对账
- 验收：λ=0 时 Δ → 2|w−v| = 0.6（v/w=0.7）。有限尺寸注：环上 k 网格无 k=π
  （N_cell 为奇数）⇒ 解析有限尺寸值 = 2√(v²+w²−2vw·cos(π/N_cell))，随 N_cell→∞ → 0.6。

C5：关联矩阵与占据谱基线
- λ²_xx = (⟨x̂²⟩−⟨x̂⟩²)/N_p，x̂ = Σ_i i·n_i（★0-based 格点序号，报告写明）。
  U=0 按占据自旋轨道求和：⟨x^p⟩ = Σ_k Σ_i i^p |ψ_k(i)|²（k = 占据自旋轨道）。
  两个填充：N_p（每空间能级 2 个自旋）与 N_p−1（最高占据能级只留 1 个自旋，取 ↑）。
- 纠缠熵：A = 前 N_A 个格点（含两个自旋）。自旋轨道关联矩阵 = I₂⊗C_spatial
  （两个自旋块相同）⇒ S = −Σ_j^{2N_A} [ν_j ln ν_j + (1−ν_j)ln(1−ν_j)]，
  ν = C_spatial 子块本征值（每个计两次）。拟合 S = (c/6)·log((L/π)sin(πN_A/N_A→L)) + C'
  即 x = log((L/π)·sin(πN_A/L))，线性回归斜率 ×6 = c。半满基态。
- 粒子增加关联矩阵（简报公式，自旋轨道 2L×2L）：
  C_e = C(N_p) − C(N_p−1)；N_p−1 填充移走的是最高占据能级的 ↑ 自旋（约定写明）。
  ⇒ U=0 下 C_e = |ψ_{HOMO}⟩⟨ψ_{HOMO}| 只作用在 ↓ 自旋块（rank-1）⇒ 本征值 {1,0,…,0}，
  占据谱 IPR = Σ n̄²/(Σ n̄)² ≡ 1。另报"自旋平均口径"（两个块各 1/2）IPR = 0.5 供对照。

预期（P 系列）：扩展相（λ 小）λ²_xx 随 N_cell 增大、c≈1；局域相（λ≥0.97）饱和、c 小。
★ 结论（2026-10-12，见报告 §7/§9）：该预期在 U=0 被**否证**——λ²_xx 两个相都随 L 线性
  （满带 ρ 短程 + 0-based 接缝伪距离），c_fit ≈ 0（有隙 ⇒ 面积律）。Δ_c 通过验收，可作为
  U≠0 的基线；λ²_xx 不作为独立判据。脚本保留原预期文字以便对照。

输出（中间 npz）：
  C4_Delta_c, C4_Delta_sp, C4_Emax, C4_Emin, C4_dos_zero   (3,7)
  C4_reconcile_dev  (3,7)   |Δ_c − Δ_sp|（应机器精度）
  C4_lam0_Delta_sp, C4_lam0_Delta_c, C4_lam0_analytic  (3,)   λ=0 验收行
  C5_lambda_xx   (3,7,2)     [N_cell, λ, 填充{N_p, N_p−1}]
  C5_S           (3,7,12)    [N_cell, λ, N_A]；C5_NA_grid (3,12)（int，0-based 格点数）
  C5_c_fit       (3,7)
  C5_Ce_eigs     (3,7) object（每元素 2L 个本征值，升序）
  C5_occ_ipr     (3,7)  +  C5_occ_ipr_spinavg (3,7)
  C5_lambda_xx_circ (3,7,2)  ★诊断量：环绕距离口径 λ²_xx（非简报定义，§9 机制分析用）
  C5_lam0_lambda_xx (3,2), C5_lam0_c_fit (3,)   λ=0 验收行
  C5_lam0_lambda_xx_circ (3,2)                   λ=0 验收行（诊断量）
"""

import sys
import time
from math import gcd

import numpy as np

# Windows 控制台常为 GBK（cp936）：无法编码的符号（⇒、≥…）会让脚本在 print 处崩掉。
# 保留控制台原生编码，只替换无法编码的字符。
try:
    if sys.stdout.encoding and sys.stdout.encoding.lower().replace("-", "") != "utf8":
        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")
except Exception:
    pass

# ── 常数（与 c1c2 脚本一致）───────────────────────────────────────
W = 1.0
V = 0.7
GOLDEN = 0.6180339887498949
LAMS = [0.30, 0.60, 0.75, 0.90, 0.95, 0.97, 0.99]
NCELLS = [17, 41, 99]
DOS_HW = 0.05          # |ε| < 0.05 计入 DOS(E≈0)
N_NA = 12              # 纠缠熵的 N_A 网格点数

OUT_DIR = r"C:\Users\32493\Desktop\data_creation\aa_ssh\tier2_step0"
NPZ_C1C2 = OUT_DIR + r"\tier2_step0_c1c2.npz"
NPZ_OUT = OUT_DIR + r"\tier2_step0_c4c5.npz"


def alpha_p(Nc):
    target = GOLDEN * Nc
    p0 = int(round(target))
    for dd in range(0, Nc):
        cands = {p0} if dd == 0 else {p0 - dd, p0 + dd}
        for c in sorted(cands):
            if 1 <= c < Nc and gcd(c, Nc) == 1:
                return c
    raise RuntimeError


def ring_T_real(L, lam, alpha, phi=0.0):
    """κ=0 ⇒ 实对称环矩阵（与 c1c2 脚本的 ring_T(κ=0) 完全同谱）。

    wrap 键 = w_{N_cell-1}（完整一个周期的胞间键，无接缝）——与 2026-10-12 修正后的
    ssh_model.py:221 及 c1c2 脚本口径一致。
    """
    Nc = L // 2
    t = np.empty(L, dtype=np.float64)
    t[0::2] = V
    wn = W * (1.0 + lam * np.cos(2.0 * np.pi * alpha * np.arange(Nc) + phi))
    t[1:L - 1:2] = wn[:Nc - 1]
    t[L - 1] = wn[Nc - 1]
    T = np.zeros((L, L), dtype=np.float64)
    idx = np.arange(L - 1)
    T[idx, idx + 1] = -t[:L - 1]
    T[idx + 1, idx] = -t[:L - 1]
    T[L - 1, 0] = -t[L - 1]
    T[0, L - 1] = -t[L - 1]
    return T


def occ_fillings(Nc):
    """两个填充的（↑ 占据能级数, ↓ 占据能级数）：
    N_p     : (Nc, Nc)           ——每空间能级双占（N_p = 2Nc = L 粒子）
    N_p − 1 : (Nc, Nc−1)         ——HOMO（第 Nc 个能级，0-based idx Nc−1）只留 ↑
    """
    return (Nc, Nc), (Nc, Nc - 1)


def lambda_xx(vecs, occ, i_site):
    """λ²_xx = Var(x̂)/N_p，x̂ = Σ_i i·n_i（★0-based 格点序号，含两自旋求和）。

    ⚠️ 多体方差（Resta–Sorella 口径，Slater 行列式精确式）：
        Var(x̂) = Σ_σ [ Σ_i i² ρ^σ_ii − Σ_ij i·j |ρ^σ_ij|² ]
        ρ^σ = 该自旋块的单粒子密度矩阵（占据空间能级的投影）。
    用两模式解析例验证过：态 (|10⟩+|01⟩)/√2、A=diag(0,1) ⇒ Var=1/4 ✓。
    注：简报 §5 C5 字面的"⟨x^p⟩ 按占据轨道求和"在 U=0 下给出 Σi²n_i−(Σin_i)²，
    均匀占据时为 ~−L²量级的大负数（非方差）；本实现为多体方差正确口径，
    差异在报告 §3/§9 写明。扩展相 ⇒ Var ~ N_p·L²（λ²_xx 随 L 发散）；局域相 ⇒ 饱和。
    """
    n_up, n_dn = occ
    A = i_site
    var = 0.0
    for m_occ in (n_up, n_dn):
        rho = vecs[:, :m_occ] @ vecs[:, :m_occ].T
        t1 = float((A * A * np.diag(rho)).sum())
        Arho = A[:, None] * rho
        t2 = float((Arho * Arho.T).sum())       # Σ_ij i·j·ρ_ij²（ρ 实对称）
        var += t1 - t2
    Np = float(n_up + n_dn)
    return var / Np


def lambda_xx_circ(vecs, occ):
    """★诊断量（非简报定义，仅用于 λ²_xx 失效机制分析，报告 §9 说明）：
    环绕距离口径 Var_circ = Σ_σ (1/2)Σ_ij d_circ(i,j)²·ρ_ij²，
    d_circ(i,j) = min(|i−j|, L−|i−j|)——消除 0-based 序号在环接缝处的伪距离。
    同一 Var_σ 的等价正定形式：Var_σ = (1/2)Σ_ij (i−j)²ρ_ij²（ρ 为投影）。
    预期：若简报口径 λ²_xx 的 L 线性增长来自接缝伪影，则本口径随 L 饱和。
    """
    n_up, n_dn = occ
    L = vecs.shape[0]
    ii = np.arange(L, dtype=np.float64)
    d = np.abs(ii[:, None] - ii[None, :])
    d = np.minimum(d, L - d)
    var = 0.0
    for m_occ in (n_up, n_dn):
        rho = vecs[:, :m_occ] @ vecs[:, :m_occ].T
        var += 0.5 * float((d * d * rho * rho).sum())
    return var / float(n_up + n_dn)


def entropies_S(vecs, Nc, NA_grid, L):
    """纠缠熵 S(N_A)：自旋轨道关联矩阵 = I₂⊗C_spatial（半满、两个自旋块相同）。"""
    P = vecs[:, :Nc] @ vecs[:, :Nc].T                  # C_spatial（L×L 投影）
    S = np.zeros(len(NA_grid))
    for j, NA in enumerate(NA_grid):
        C = P[:NA, :NA]
        nu = np.linalg.eigvalsh(C)
        nu = np.clip(nu, 0.0, 1.0)
        nu_all = np.concatenate([nu, nu])              # 自旋 ×2
        t1 = np.where(nu_all > 0, -nu_all * np.log(np.maximum(nu_all, 1e-300)), 0.0)
        t2 = np.where(nu_all < 1, -(1 - nu_all) * np.log(np.maximum(1 - nu_all, 1e-300)), 0.0)
        S[j] = float((t1 + t2).sum())
    return S


def fit_c(S, NA_grid, L):
    """S = (c/6)·log((L/π)sin(πN_A/L)) + C' ⇒ c = 6·slope。"""
    x = np.log((L / np.pi) * np.sin(np.pi * NA_grid / L))
    slope, intercept = np.polyfit(x, S, 1)
    return 6.0 * float(slope), float(slope), float(intercept)


def ce_eigs_ipr(vecs, Nc):
    """C_e = C(N_p) − C(N_p−1)（自旋轨道 2L×2L；N_p−1 移走 HOMO 的 ↑）。

    显式数值构造（不做解析假设）：
      C(N_p)   : ↑ 块 = ↓ 块 = P_{:Nc}（前 Nc 个空间能级投影）
      C(N_p−1) : ↑ 块 = P_{:Nc}（HOMO 的 ↑ 还在），↓ 块 = P_{:Nc−1}
    ⇒ 预期 Ce 的 ↑ 块 = 0、↓ 块 = |ψ_HOMO⟩⟨ψ_HOMO|（rank-1）⇒ 本征值 {1,0,…,0}、IPR=1。
    自旋平均口径（供对照，解析）：两块各 (1/2)·rank-1 ⇒ {0.5,0.5,0,…} ⇒ IPR=0.5。
    """
    L = vecs.shape[0]
    Pn = vecs[:, :Nc] @ vecs[:, :Nc].T
    Pm = vecs[:, :Nc - 1] @ vecs[:, :Nc - 1].T
    C_Np = np.zeros((2 * L, 2 * L))
    C_Nm1 = np.zeros((2 * L, 2 * L))
    C_Np[:L, :L] = Pn
    C_Np[L:, L:] = Pn
    C_Nm1[:L, :L] = Pn
    C_Nm1[L:, L:] = Pm
    Ce = C_Np - C_Nm1
    ev = np.linalg.eigvalsh(Ce)
    ipr = float((ev ** 2).sum() / (ev.sum() ** 2))
    ipr_spinavg = 0.5
    return ev, ipr, ipr_spinavg


def main():
    t_all = time.time()
    print(f"Python: {sys.executable}")
    print(f"numpy:  {np.__version__}")

    d = np.load(NPZ_C1C2, allow_pickle=True)
    Teigs = d["C1_T_eigs"]                      # (3,7) object，φ=0,κ=0 环谱

    n_Nc, n_lam = len(NCELLS), len(LAMS)
    # C4
    Delta_c = np.zeros((n_Nc, n_lam)); Delta_sp = np.zeros((n_Nc, n_lam))
    Emax = np.zeros((n_Nc, n_lam)); Emin = np.zeros((n_Nc, n_lam))
    dos_zero = np.zeros((n_Nc, n_lam)); rec_dev = np.zeros((n_Nc, n_lam))
    lam0_sp = np.zeros(n_Nc); lam0_c = np.zeros(n_Nc); lam0_ana = np.zeros(n_Nc)
    # C5
    lxx = np.zeros((n_Nc, n_lam, 2))
    lxx_circ = np.zeros((n_Nc, n_lam, 2))
    S_all = np.zeros((n_Nc, n_lam, N_NA))
    NA_all = np.zeros((n_Nc, N_NA), dtype=int)
    c_fit = np.zeros((n_Nc, n_lam))
    Ce_eigs = np.empty((n_Nc, n_lam), dtype=object)
    occ_ipr = np.zeros((n_Nc, n_lam)); occ_ipr_sa = np.zeros((n_Nc, n_lam))
    lam0_lxx = np.zeros((n_Nc, 2)); lam0_cfit = np.zeros(n_Nc)
    lam0_lxx_circ = np.zeros((n_Nc, 2))

    print("=" * 72)
    print("C4/C5：U=0 四件套基线（环，φ=0,κ=0）")
    print("=" * 72)
    for iN, Nc in enumerate(NCELLS):
        L = 2 * Nc
        p = alpha_p(Nc)
        alpha = p / Nc
        i_site = np.arange(L, dtype=np.float64)
        NA_grid = np.unique(np.round(np.linspace(2, L - 2, N_NA)).astype(int))
        NA_all[iN, :len(NA_grid)] = NA_grid
        NA_full = NA_all[iN]
        print(f"\nN_cell={Nc} (L={L}), p={p}, α={alpha:.10f}")

        # ── λ=0 验收行（C4 的 Δ 与 C5 的 λ²_xx/c）───────────────
        eps0, vecs0 = np.linalg.eigh(ring_T_real(L, 0.0, alpha))
        lam0_sp[iN] = eps0[Nc] - eps0[Nc - 1]
        E0 = 2.0 * eps0[:Nc].sum()
        lam0_c[iN] = (E0 + eps0[Nc]) + (E0 - eps0[Nc - 1]) - 2.0 * E0
        # 解析有限尺寸：Δ = 2·min_k √(v²+w²−2vw·cos k)？——环上正能带最小
        # E_+(k)=|v+w e^{ik}|（每胞键 v、w；wrap=w 均匀）⇒ k=2πm/Nc 无 π ⇒
        # 最近 π 的 k 距 π 为 π/Nc（Nc 奇）⇒ 解析 Δ = 2√(v²+w²−2vw cos(π/Nc))
        lam0_ana[iN] = 2.0 * np.sqrt(V * V + W * W - 2 * V * W * np.cos(np.pi / Nc))
        f_Np, f_Nm1 = occ_fillings(Nc)
        lam0_lxx[iN, 0] = lambda_xx(vecs0, f_Np, i_site)
        lam0_lxx[iN, 1] = lambda_xx(vecs0, f_Nm1, i_site)
        lam0_lxx_circ[iN, 0] = lambda_xx_circ(vecs0, f_Np)
        lam0_lxx_circ[iN, 1] = lambda_xx_circ(vecs0, f_Nm1)
        # S 实现自检：环+半满 ⇒ S(N_A) = S(L−N_A)（自旋块相同已含因子 2）
        na_chk = NA_grid[2]
        s_a = entropies_S(vecs0, Nc, np.array([na_chk]), L)[0]
        s_b = entropies_S(vecs0, Nc, np.array([L - na_chk]), L)[0]
        sym_dev = abs(s_a - s_b)
        S0 = entropies_S(vecs0, Nc, NA_full[NA_full > 0], L)
        lam0_cfit[iN] = fit_c(S0, NA_full[NA_full > 0], L)[0]
        print(f"  [S 自检] S({na_chk})={s_a:.10f}  S({L-na_chk})={s_b:.10f}  "
              f"|Δ|={sym_dev:.2e}（应≈0）")
        print(f"  [λ=0 验收] Δ_sp={lam0_sp[iN]:.6f}  Δ_c={lam0_c[iN]:.6f}  "
              f"解析有限尺寸={lam0_ana[iN]:.6f}（∞ 尺寸 2|w−v|=0.6）  "
              f"λ²_xx={lam0_lxx[iN,0]:.3f}/{lam0_lxx[iN,1]:.3f}  "
              f"circ={lam0_lxx_circ[iN,0]:.3f}/{lam0_lxx_circ[iN,1]:.3f}  "
              f"c={lam0_cfit[iN]:.4f}")

        for il, lam in enumerate(LAMS):
            # ── C4：单粒子侧（用 C1 谱）+ 多体对账 ───────────────
            eps = Teigs[iN, il]
            Delta_sp[iN, il] = eps[Nc] - eps[Nc - 1]
            Emax[iN, il] = eps[-1]
            Emin[iN, il] = eps[0]
            dos_zero[iN, il] = float((np.abs(eps) < DOS_HW).sum()) / L
            E0 = 2.0 * eps[:Nc].sum()
            Ep = E0 + eps[Nc]          # E_GS(N_p+1)
            Em = E0 - eps[Nc - 1]      # E_GS(N_p−1)
            Delta_c[iN, il] = Ep + Em - 2.0 * E0
            rec_dev[iN, il] = abs(Delta_c[iN, il] - Delta_sp[iN, il])

            # ── C5：本征向量（实对称）────────────────────────────
            _, vecs = np.linalg.eigh(ring_T_real(L, lam, alpha))
            lxx[iN, il, 0] = lambda_xx(vecs, f_Np, i_site)
            lxx[iN, il, 1] = lambda_xx(vecs, f_Nm1, i_site)
            lxx_circ[iN, il, 0] = lambda_xx_circ(vecs, f_Np)
            lxx_circ[iN, il, 1] = lambda_xx_circ(vecs, f_Nm1)
            S = entropies_S(vecs, Nc, NA_grid, L)
            S_all[iN, il, :len(NA_grid)] = S
            c_fit[iN, il] = fit_c(S, NA_grid, L)[0]
            ev, ipr, ipr_sa = ce_eigs_ipr(vecs, Nc)
            Ce_eigs[iN, il] = ev
            occ_ipr[iN, il] = ipr
            occ_ipr_sa[iN, il] = ipr_sa
            print(f"  λ={lam:.2f}  Δ_sp={Delta_sp[iN, il]:+.6f}  Δ_c={Delta_c[iN, il]:+.6f}"
                  f"  |对账|={rec_dev[iN, il]:.1e}  E_max={Emax[iN, il]:+.4f}  "
                  f"dos₀={dos_zero[iN, il]:.4f}")
            print(f"          λ²_xx(N_p/N_p−1)={lxx[iN, il, 0]:.2f}/{lxx[iN, il, 1]:.2f}"
                  f"  circ={lxx_circ[iN, il, 0]:.2f}/{lxx_circ[iN, il, 1]:.2f}"
                  f"  c={c_fit[iN, il]:+.4f}  occ_IPR={occ_ipr[iN, il]:.4f}")

    # 预期检查（P 系列）
    print("\n[C5 预期检查] λ²_xx 随 N_cell 的标度（N_p 填充）：")
    for il, lam in enumerate(LAMS):
        print(f"  λ={lam:.2f}  " +
              "  ".join(f"N{NCELLS[iN]}:{lxx[iN, il, 0]:8.2f}"
                        for iN in range(n_Nc)) +
              "   （扩展相应随 N 增大；局域相饱和）")
    print("\n[C5 机制诊断] 环绕距离口径 λ²_xx_circ（N_p 填充；★诊断量，非简报定义）：")
    for il, lam in enumerate(LAMS):
        print(f"  λ={lam:.2f}  " +
              "  ".join(f"N{NCELLS[iN]}:{lxx_circ[iN, il, 0]:8.2f}"
                        for iN in range(n_Nc)) +
              "   （若此口径随 N 饱和而简报口径随 L 线性增长 ⇒ 接缝伪影证实）")
    print("\n[C5 预期检查] c_fit（扩展相 ≈1）：")
    for il, lam in enumerate(LAMS):
        print(f"  λ={lam:.2f}  " +
              "  ".join(f"N{NCELLS[iN]}:{c_fit[iN, il]:+.4f}"
                        for iN in range(n_Nc)))

    np.savez(NPZ_OUT,
             C4_Delta_c=Delta_c, C4_Delta_sp=Delta_sp,
             C4_Emax=Emax, C4_Emin=Emin, C4_dos_zero=dos_zero,
             C4_reconcile_dev=rec_dev,
             C4_lam0_Delta_sp=lam0_sp, C4_lam0_Delta_c=lam0_c,
             C4_lam0_analytic=lam0_ana,
             C5_lambda_xx=lxx, C5_lambda_xx_circ=lxx_circ,
             C5_S=S_all, C5_NA_grid=NA_all, C5_c_fit=c_fit,
             C5_Ce_eigs=Ce_eigs, C5_occ_ipr=occ_ipr,
             C5_occ_ipr_spinavg=occ_ipr_sa,
             C5_lam0_lambda_xx=lam0_lxx, C5_lam0_c_fit=lam0_cfit,
             C5_lam0_lambda_xx_circ=lam0_lxx_circ,
             meta_lam=np.array(LAMS), meta_Ncell=np.array(NCELLS),
             meta_v=np.float64(V), meta_w=np.float64(W))
    print(f"\n已保存: {NPZ_OUT}")
    print(f"总耗时 {time.time()-t_all:.1f}s")


if __name__ == "__main__":
    main()
