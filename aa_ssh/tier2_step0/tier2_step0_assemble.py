#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tier2_step0_assemble.py —— 合并三个中间 npz 为最终交付 npz + 打印报告用数字摘要
================================================================================
输入（tier2_step0\\ 下）：
  tier2_step0_c1c2.npz    （C1 完整 + C2_*；2026-10-12 wrap 修正后 P1 通过、C2 已执行）
  tier2_step0_c3.npz      （C3 验收闸门，已通过）
  tier2_step0_c4c5.npz    （C4/C5 U=0 基线 + circ 机制诊断）
输出（简报交付路径，aa_ssh\\ 根）：
  tier2_step0_data_20261012.npz
    - 简报 §7.2 的全部 key（C2_* 已填；C2_status 注明口径）
    - 额外保留：C1 机制对照（dev_table/wrap_legacy/dev_lam0/egs_grid/egs_phi）、
      C3 曲线（gamma1/gamma2/r/Egrid）、C4 对账与 λ=0 验收行、
      C5 机制诊断（lambda_xx_circ）与 λ=0 验收行
    - meta_*：alpha 口径（C1/C2/C4/C5 = 有理 p/Nc；C3 = 无理 golden）
"""
import sys
import numpy as np

# Windows 控制台常为 GBK：无法编码的符号会崩在 print 处，替换而非抛错。
try:
    if sys.stdout.encoding and sys.stdout.encoding.lower().replace("-", "") != "utf8":
        sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

OUT_DIR = r"C:\Users\32493\Desktop\data_creation\aa_ssh\tier2_step0"
NPZ_FINAL = r"C:\Users\32493\Desktop\data_creation\aa_ssh\tier2_step0_data_20261012.npz"

d1 = np.load(OUT_DIR + r"\tier2_step0_c1c2.npz", allow_pickle=True)
d3 = np.load(OUT_DIR + r"\tier2_step0_c3.npz", allow_pickle=True)
d45 = np.load(OUT_DIR + r"\tier2_step0_c4c5.npz", allow_pickle=True)

meta_lam = np.array([0.30, 0.60, 0.75, 0.90, 0.95, 0.97, 0.99])
meta_Ncell = np.array([17, 41, 99])
meta_p = np.array([11, 25, 61])                 # alpha_p(Nc)：17→11, 41→25, 99→61
meta_alpha = meta_p / meta_Ncell                # 有理逼近口径（C1/C2/C4/C5）
meta_v = np.float64(0.7)
meta_w = np.float64(1.0)
meta_seed = np.array("全确定性计算，无随机数（无 Lanczos 随机初值、无采样噪声）")
meta_python = np.array(sys.executable + " | numpy " + np.__version__)
meta_alpha_note = np.array(
    "C1/C2/C4/C5 用有理逼近 α=p/N_cell（p=11/25/61）；"
    "C3 用无理 golden=0.6180339887498949（与 aa_ssh_lyap_engine 一致）")

out = {}
# ── C1（完整）+ C2（wrap 修正后 P1 通过 ⇒ 已执行）────────────────────
for k in d1.files:
    out[k] = d1[k]
# C2_* 在 d1 中为 None 时补齐 §7.2 的 key，并在 C2_status 里注明口径
for k in ("C2_dEkphi", "C2_num", "C2_den", "C2_phi0", "C2_kappa0"):
    if k not in out:
        out[k] = np.array(None)
_c2 = out.get("C2_dEkphi")
_c2_ok = isinstance(_c2, np.ndarray) and getattr(_c2, "shape", None) == (7, 3, 3)
out["C2_status"] = np.array(
    "已执行：环 wrap = w_{N_cell-1}（完整周期，无接缝），C1 P1 周期性闸门通过（maxdev~1e-14）；"
    "δE_κφ = [E_GS(φ0,κ0+δs)−E_GS(φ0,κ0)]/[E_GS(φ0+δs,κ0)−E_GS(φ0)]，"
    "(φ0,κ0)=E_GS 最小点，d∈{π/20,π/40,π/80}"
    if _c2_ok else
    "未执行：C1 P1 周期性闸门失败（maxdev ~ O(1/N_cell) ≠ 0），"
    "δE_κφ 判据所需的 φ→φ+2π/N_cell 谱等价前提在本模型环约定下不成立")
# ── C3 ─────────────────────────────────────────────────────────────
for k in d3.files:
    out[k] = d3[k]
# ── C4/C5 ──────────────────────────────────────────────────────────
for k in d45.files:
    out[k] = d45[k]
# ── meta ───────────────────────────────────────────────────────────
out.update(meta_lam=meta_lam, meta_Ncell=meta_Ncell,
           meta_alpha=meta_alpha, meta_p=meta_p,
           meta_v=meta_v, meta_w=meta_w,
           meta_seed=meta_seed, meta_python=meta_python,
           meta_alpha_note=meta_alpha_note)

np.savez_compressed(NPZ_FINAL, **out)
print(f"已合并 {len(out)} 个 key → {NPZ_FINAL}\n")

# ── 报告用数字摘要 ─────────────────────────────────────────────────
print("=" * 72)
print("[C1] 周期性 maxdev（主线 wrap = w_{N_cell-1} 完整周期环；闸门 1e-6）")
for il, lam in enumerate(meta_lam):
    print(f"  λ={lam:.2f}  maxdev={d1['C1_periodicity_maxdev'][il]:.3e}")
print("[C1] 机制对照 wrap0_legacy（修正前口径 wrap=w_0，接缝环）maxdev：")
wa = d1["C1_dev_wrap_legacy"]
for il, lam in enumerate(meta_lam):
    print(f"  λ={lam:.2f}  " + "  ".join(
        f"N{meta_Ncell[iN]}:{wa[iN, il]:.1e}" for iN in range(3)))
print(f"[C1] λ=0 自检 dev_lam0 = {d1['C1_dev_lam0']}")
print(f"[C1] EGS_grid 形状 = {d1['C1_EGS_grid'].shape}（原始 E_GS(φ,κ) 已交付）")
print()
print("=" * 72)
if _c2_ok:
    rg = out["C2_dEkphi"]
    print("[C2] δE_κφ（E_GS 最小点；行 λ，列 N_cell，每个三条 d）")
    for il, lam in enumerate(meta_lam):
        for iN, Nc in enumerate(meta_Ncell):
            print(f"  λ={lam:.2f} N_cell={Nc:2d}  " +
                  "  ".join(f"d=π/{20*2**k}:{rg[il, iN, k]:+.6f}" for k in range(3)))
    print("[C2] 最接近 1 的 λ（按 N_cell，三种 d 各自报）")
    for k, dden in enumerate((20, 40, 80)):
        line = []
        for iN, Nc in enumerate(meta_Ncell):
            vals = rg[:, iN, k]
            ilb = int(np.argmin(np.abs(vals - 1.0)))
            line.append(f"N{Nc}:λ={meta_lam[ilb]:.2f}({vals[ilb]:+.4f})")
        print(f"  d=π/{dden}  " + "  ".join(line))
else:
    print("[C2] 未执行（见 C2_status）")
print()
print("=" * 72)
print("[C3] ε_c(λ) 与 §2.2 硬事实验收")
lam3 = d3["C3_lam"]
eps_c = d3["C3_eps_c"]
for i, lam in enumerate(lam3):
    print(f"  λ={lam:.2f}  cover={d3['C3_cover'][i]:.3f}  "
          f"nseg={d3['C3_nseg'][i]}  ε_c={eps_c[i]:.6f}")
i10 = int(np.argmin(np.abs(lam3 - 0.10)))
i90 = int(np.argmin(np.abs(lam3 - 0.90)))
print(f"  对照硬事实：ε_c(0.10) 理论 1.696±0.002 ⇒ 实测 {eps_c[i10]:.6f}，"
      f"|Δ|={abs(eps_c[i10]-1.696):.4f}")
print(f"                ε_c(0.90) 理论 0.096–0.105 ⇒ 实测 {eps_c[i90]:.6f}，"
      f"|Δ|={abs(eps_c[i90]-0.1005):.4f}")
print()
print("=" * 72)
print("[C4] Δ_sp(λ)（N_cell=99 为主，间隙闭合 vs λ_c^loc 对照）")
ds = d45["C4_Delta_sp"]
for il, lam in enumerate(meta_lam):
    print(f"  λ={lam:.2f}  " + "  ".join(
        f"N{meta_Ncell[iN]}:{ds[iN, il]:+.6f}" for iN in range(3)))
print(f"[C4] 对账 |Δ_c−Δ_sp| 全网格 max = {d45['C4_reconcile_dev'].max():.2e}")
print(f"[C4] λ=0 验收：Δ_sp = {d45['C4_lam0_Delta_sp']}（解析有限尺寸 "
      f"{d45['C4_lam0_analytic']}）")
print()
print("[C5] 机制诊断对比（N_p 填充）：简报口径 λ²_xx vs 环绕口径 circ")
lx, lc = d45["C5_lambda_xx"], d45["C5_lambda_xx_circ"]
for il, lam in enumerate(meta_lam):
    print(f"  λ={lam:.2f}  简报口径 " + "  ".join(
        f"N{meta_Ncell[iN]}:{lx[iN, il, 0]:7.2f}" for iN in range(3)) +
        "   circ " + "  ".join(
        f"{lc[iN, il, 0]:6.2f}" for iN in range(3)))
print()
print("[C5] c_fit（扩展相预期 ≈1）")
cf = d45["C5_c_fit"]
for il, lam in enumerate(meta_lam):
    print(f"  λ={lam:.2f}  " + "  ".join(
        f"N{meta_Ncell[iN]}:{cf[iN, il]:+.4f}" for iN in range(3)))
print(f"[C5] occ_ipr 全网格 = 唯一值 {np.unique(d45['C5_occ_ipr'])}；"
      f"spinavg 口径 = {d45['C5_occ_ipr_spinavg'][0, 0]}")
print(f"[C5] λ=0 验收行：λ²_xx={d45['C5_lam0_lambda_xx'][:, 0]}  "
      f"circ={d45['C5_lam0_lambda_xx_circ'][:, 0]}  c={d45['C5_lam0_c_fit']}")
