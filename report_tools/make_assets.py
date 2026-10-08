#!/usr/bin/env python3
"""make_assets.py — PPT 公式与示意图素材 → report_final/assets/"""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 仓库根（脚本已移入 report_tools/）
OUT = os.path.join(HERE, "report_final", "assets")
os.makedirs(OUT, exist_ok=True)

NAVY = "#1F3864"

def formula(name, tex, fontsize=30, color=NAVY):
    fig = plt.figure(figsize=(10, 1.6))
    fig.text(0.5, 0.5, tex, ha="center", va="center", fontsize=fontsize, color=color)
    fig.savefig(os.path.join(OUT, name), dpi=220, transparent=True,
                bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("formula ✓", name)

formula("f_hamil.png",
        r"$H \;=\; -\sum_{i,\sigma} t_i \, c^{\dagger}_{i\sigma} c^{\ }_{i+1,\sigma}"
        r" \;+\; U \sum_i n_{i\uparrow} n_{i\downarrow},"
        r" \qquad t_i \in \{t_1,\, t_2\}$")
formula("f_rbf.png",
        r"$k_C(x,x') \;=\; \exp\!\left(-\gamma\,\|x-x'\|^2\right)$")
formula("f_qkm.png",
        r"$K_Q(x,x') \;=\; \left|\,\langle \varphi(x) \,|\, \varphi(x') \rangle\,\right|^2$")
formula("f_zak.png",
        r"$\gamma_{up} \;=\; i \oint \langle u_k \,|\, \partial_k u_k \rangle \, dk"
        r" \;\in\; \{0, \pi\}$")
formula("f_ee.png",
        r"$S_{vN} \;=\; -\,\mathrm{Tr}\, \rho_A \ln \rho_A$")
formula("f_dqap.png",
        r"$|\psi(\theta)\rangle \;=\; \prod_{m=1}^{M} U_m(\theta_m)\,|0\rangle"
        r" \;\;\longrightarrow\;\; Q \;=\; \left|\langle \psi(\theta) \,|\, \psi_{\mathrm{ED}} \rangle\right|^2 \;\approx\; 1$")

# ---------------------------------------------------------------- 线路示意图
fig, ax = plt.subplots(figsize=(9.2, 3.0))
wire_y = [1.0, 0.0]
for y in wire_y:
    ax.plot([0.15, 8.1], [y, y], color="#333", lw=1.6, zorder=1)
ax.text(0.02, 1.0, "$q_1$", fontsize=15, va="center", ha="right", color="#333")
ax.text(0.02, 0.0, "$q_0$", fontsize=15, va="center", ha="right", color="#333")

def gate(x, y, label, w=0.62, h=0.52, fc="#EAF2F8", ec="#2471A3"):
    ax.add_patch(Rectangle((x - w/2, y - h/2), w, h, fc=fc, ec=ec, lw=1.4, zorder=3))
    ax.text(x, y, label, ha="center", va="center", fontsize=12.5, zorder=4, color="#1B4F72")

def cz(x, y1, y2):
    for y in (y1, y2):
        ax.plot(x, y, marker="o", ms=8, color="#2471A3", zorder=4)
    ax.plot([x, x], [y1, y2], color="#2471A3", lw=1.6, zorder=2)

# 第一段：H, Rz(2x)
gate(0.9, 1.0, "$H$")
gate(0.9, 0.0, "$H$")
gate(1.9, 1.0, "$R_z(2x_1)$", w=0.95)
gate(1.9, 0.0, "$R_z(2x_0)$", w=0.95)
cz(3.05, 1.0, 0.0)
# 第二段：H, Rz(2 x0 x1)
gate(4.1, 1.0, "$H$")
gate(4.1, 0.0, "$H$")
gate(5.15, 1.0, "$R_z(2x_0x_1)$", w=1.35)
gate(5.15, 0.0, "$R_z(2x_0x_1)$", w=1.35)
cz(6.3, 1.0, 0.0)
ax.annotate("", xy=(7.75, 0.5), xytext=(7.05, 0.5),
            arrowprops=dict(arrowstyle="->", color="#555", lw=1.6))
ax.text(7.9, 0.5, r"$\times\, d$ 层", fontsize=14, va="center", color="#555")
ax.set_xlim(-0.45, 9.2)
ax.set_ylim(-0.55, 1.65)
ax.axis("off")
ax.set_title("ZZ 型特征图线路 $U_\\varphi(x)$（示意）：数据 → 旋转角，纠缠子产生二阶交叉项",
             fontsize=13.5, color=NAVY, pad=10)
fig.savefig(os.path.join(OUT, "circuit_featuremap.png"), dpi=200,
            bbox_inches="tight", pad_inches=0.08, transparent=True)
plt.close(fig)
print("circuit ✓")

# ---------------------------------------------------------------- 标签地图（干净版）
topo = np.load(os.path.join(HERE, "topo_dataset_full.npz"))
t1v, t2v, Uv, lab = topo["t1_vals"], topo["t2_vals"], topo["U_vals"], topo["label"]
from matplotlib.colors import ListedColormap, BoundaryNorm   # noqa: E402

cmap = ListedColormap(["#943126", "#1F4E79", "#D5D8DC"])   # 0 平庸 / 1 拓扑 / 2 临界带
norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.3), sharey=True)
for ax, uv, name in zip(axes, [0.0, 2.0, 4.0], ["U = 0", "U = 2", "U = 4"]):
    u = int(np.argmin(np.abs(Uv - uv)))
    im = ax.imshow(lab[:, :, u].T, origin="lower", cmap=cmap, norm=norm,
                   extent=[t1v[0], t1v[-1], t2v[0], t2v[-1]],
                   interpolation="nearest", aspect="auto")
    ax.plot(t1v, t1v, "--", color="black", lw=1.1, alpha=0.75)
    ax.set_title(name, fontsize=13)
    ax.set_xlabel("$t_1$", fontsize=12)
axes[0].set_ylabel("$t_2$", fontsize=12)
cbar = fig.colorbar(im, ax=axes, orientation="horizontal",
                    fraction=0.05, pad=0.16, ticks=[0, 1, 2])
cbar.ax.set_xticklabels(["平庸 γ=0", "拓扑 γ=π", "临界带（不训练）"], fontsize=11.5)
fig.suptitle("γ_up 拓扑标签地图（13×13 网格）——黑色虚线 = 解析相变线 $t_1 = t_2$", fontsize=14, y=1.02)
fig.savefig(os.path.join(OUT, "label_maps.png"), dpi=190,
            bbox_inches="tight", pad_inches=0.1)
plt.close(fig)
print("label_maps ✓")

# ---------------------------------------------------------------- 三栏总览示意图
fig, ax = plt.subplots(figsize=(11.5, 4.6))
ax.set_xlim(0, 11.5)
ax.set_ylim(0, 4.6)
ax.axis("off")

def box(x, y, w, h, text, fc, ec, fs=12.5, tc="#1F3864", weight="normal"):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1.6, zorder=2))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs,
            color=tc, zorder=3, weight=weight, linespacing=1.5)

def arrow(x1, y1, x2, y2, color="#555"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=16, color=color, lw=1.8, zorder=1))

box(0.25, 1.55, 2.5, 1.6, "同一批数据\n(13×13×7 网格)\n经典多体特征\n+ γ_up 拓扑标签", "#FDFEFE", "#333")
tracks = [
    (4.0, 3.3, "栏① 经典核\n\n经典5特征 → RBF核 → SVM", "#EAF2F8", "#2471A3"),
    (4.0, 1.75, "栏② 量子核\n\n同特征 → ZZ特征图 → 保真度核 → SVM", "#FDEDEC", "#C0392B"),
    (4.0, 0.2, "栏③ 量子生成特征\n\nDQAP 变分基态 → fidelity / 读出 → SVM", "#FEF9E7", "#B7950B"),
]
for x, yy, t, fc, ec in tracks:
    box(x, yy, 4.6, 1.15, t, fc, ec, fs=12)
    arrow(2.85, 2.35, 3.95, yy + 0.575)
box(9.4, 1.55, 1.85, 1.6, "同点对决\n\naccuracy\nKTA\n决策图", "#F4F6F7", "#777", fs=12)
for x, yy, _, _, _ in tracks:
    arrow(8.7, yy + 0.575, 9.35, 2.35)
fig.savefig(os.path.join(OUT, "diagram_three_tracks.png"), dpi=200,
            bbox_inches="tight", pad_inches=0.08, transparent=True)
plt.close(fig)
print("diagram ✓")
print("ASSETS DONE →", OUT)
