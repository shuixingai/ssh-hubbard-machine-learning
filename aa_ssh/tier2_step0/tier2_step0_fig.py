#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""tier2_step0_fig.py —— 从最终 npz 生成报告配图（数据零重算，全部读 tier2_step0_data_20261012.npz）。
布局：2 行。(a)(b) 第一行；(c)(d1)(d2) 第二行 —— (d) 拆"简报口径/circ 口径"两个并排 panel。"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "sans-serif"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt

NPZ = r"C:\Users\32493\Desktop\data_creation\aa_ssh\tier2_step0_data_20261012.npz"
OUT = r"C:\Users\32493\Desktop\data_creation\aa_ssh\tier2_step0_fig_20261012.png"

d = np.load(NPZ, allow_pickle=True)
lam = d["meta_lam"]; Nc = d["meta_Ncell"]
fig = plt.figure(figsize=(14.5, 9.5))

ax = fig.add_subplot(2, 4, (1, 2))
# ── (a) C1：周期性偏差，主线 vs 修正前对照 ────────────────────────
ax.semilogy(lam, d["C1_periodicity_maxdev"], "o-",
            label="主线 wrap=$w_{N-1}$（完整周期环，2026-10-12 修正后）")
ax.semilogy(lam, d["C1_dev_wrap_legacy"].max(axis=0), "s--",
            label="对照 wrap=$w_0$（修正前代码口径，接缝环）")
ax.axhline(1e-6, color="r", ls=":", label="闸门 1e-6")
ax.set_xlabel("λ"); ax.set_ylabel("maxdev = |E_GS(φ+2π/N)−E_GS(φ)|")
ax.set_title("(a) C1: P1 周期性验证（修正后成立 -> δE_κφ 可算；接缝环则破缺）")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# ── (b) C3：ε_c(λ) 谱 ─────────────────────────────────────────────
ax = fig.add_subplot(2, 4, (3, 4))
lam3 = d["C3_lam"]; eps = d["C3_eps_c"]
m = ~np.isnan(eps)
ax.plot(lam3[m], eps[m], "o-", label="ε_c(λ)（段上边界+ΔE/2 口径）")
ax.errorbar([0.10], [1.696], yerr=0.002, fmt="r_", capsize=6, label="硬事实 ε_c(0.10)=1.696±0.002")
ax.fill_between([0.09, 0.11], [0.096]*2, [0.107]*2, color="g", alpha=0.25, label="硬事实区间 ε_c(0.90)∈0.096–0.105")
ax.axvspan(0.95, 0.97, color="gray", alpha=0.2, label="λ_c^loc∈(0.95,0.97]（0.95 仍有段；0.97 起 nseg=0）")
ax.set_xlabel("λ"); ax.set_ylabel("ε_c（迁移率边，能量单位 w=1）")
ax.set_title("(b) C3: ε_c(λ) 复算（验收 |Δ|=0.0002 / 0.0003 < 0.02）")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# ── (c) C4：Δ_sp(λ) ──────────────────────────────────────────────
ax = fig.add_subplot(2, 4, (5, 6))
ds = d["C4_Delta_sp"]
for iN, n in enumerate(Nc):
    ax.plot(lam, ds[iN], "o-", label=f"N_cell={n} (L={2*n})")
ax.axhline(0, color="k", lw=0.5)
ax.axvspan(0.95, 0.97, color="gray", alpha=0.2)
_d99 = ds[-1, -1]        # N_cell=99, λ=0.99
ax.annotate(f"N99: $\\Delta_{{sp}}$(λ=0.99)={_d99:+.3f}；λ≥0.97 起无扩展段(ε_c=NaN)\n"
            "wrap 修正后 Δ_sp 在 λ≈0.90 取最小(0.033)且不再塌缩\n"
            "--> 无\"带隙闭合\"证据（旧塌缩是接缝伪影）",
            xy=(0.99, _d99), xytext=(0.36, 0.28), fontsize=8,
            arrowprops=dict(arrowstyle="->", alpha=0.6))
ax.set_xlabel("λ"); ax.set_ylabel("Δ_sp = ε_{N+1}−ε_N")
ax.set_title("(c) C4: 单粒子带隙（Δ_c 与 Δ_sp 对账 max 2.7e-14）")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# ── (d1)(d2) C5：λ²_xx 简报口径 / circ 口径 N 标度 ─────────────────
lx = d["C5_lambda_xx"]; lc = d["C5_lambda_xx_circ"]
sel = [(0.30, "o"), (0.75, "s"), (0.90, "D"), (0.95, "P"), (0.97, "^"), (0.99, "v")]
ax = fig.add_subplot(2, 4, 7)
for lam_v, mk in sel:
    il = int(np.argmin(np.abs(lam - lam_v)))
    ax.plot(2*Nc, lx[:, il, 0], mk+"-", color=f"C{il}", label=f"λ={lam_v:.2f}")
ax.plot(2*Nc, 2*Nc/2, "k:", alpha=0.6, label="L/2 参考线")
ax.set_xlabel("L = 2·N_cell"); ax.set_ylabel("λ²_xx（简报口径）")
ax.set_title("(d1) 简报口径：所有 λ 都随 L 线性 -> 无区分度")
ax.legend(fontsize=7); ax.grid(alpha=0.3)

ax = fig.add_subplot(2, 4, 8)
for lam_v, mk in sel:
    il = int(np.argmin(np.abs(lam - lam_v)))
    ax.plot(2*Nc, lc[:, il, 0], mk+"--", color=f"C{il}", label=f"λ={lam_v:.2f}")
ax.set_xlabel("L = 2·N_cell"); ax.set_ylabel("λ²_xx（circ 口径，★诊断量）")
ax.set_title("(d2) circ 口径：扩展相(0.30–0.75)扁平 ~0.77–1.38；局域相(0.99)饱和 ~2.9；λ=0.90 随 L 增长")
ax.legend(fontsize=7); ax.grid(alpha=0.3)

fig.suptitle("Tier-2 Step 0 (U=0)：δE_κφ 前提检验 + 判据四件套基线 | v/w=0.7, w=1 | data: tier2_step0_data_20261012.npz",
             fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(OUT, dpi=150)
print("saved:", OUT)
