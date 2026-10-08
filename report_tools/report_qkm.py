#!/usr/bin/env python3
"""
report_qkm.py — 三栏对决汇总图（栏②量子核 + 栏③DQAP烟测 + 三栏同点表）
================================================================================
从既有 npz 结果重建汇报图，输出到 report_final/：
    fig_qkm_acc_kta.png        栏② 两组实验 acc + KTA 对比
    fig_qkm_decision_map.png   栏② (t1,t2) 决策图（qkm_ml_M3 旧口径 312 点）
    fig_qkm_kernel_scatter.png 量子核 vs RBF 核逐对散点（信息等价性直观图）
    fig_qkm_track3.png         栏③ DQAP 烟测 3 点（Q 值 + 核矩阵）
    summary_three_tracks.md    三栏数字汇总（一页 md）

只读 npz + 画图，不做任何重训练。口径与 README「口径警示」一致。
"""

import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 仓库根（脚本已移入 report_tools/）
os.chdir(_HERE)
sys.path.insert(0, _HERE)

from baseline_ml import build_features_grid, load_aligned   # noqa: E402
from kernel_ml_utils import kta, rbf_matrix           # noqa: E402

OUT = os.path.join(_HERE, "report_final")
os.makedirs(OUT, exist_ok=True)

# 中文字体
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110

C_Q = "#C0392B"      # 量子核 红
C_C = "#2471A3"      # 经典核 蓝
C_C5 = "#1E8449"     # classical5 绿
C_NULL = "#7F8C8D"

# ---------------------------------------------------------------- 载入结果
fm_strong = np.load("qiskit_simulation/qkm_featuremap.npz", allow_pickle=True)
fm_weak = np.load("qiskit_simulation/qkm_featuremap_weak5.npz", allow_pickle=True)
base5 = np.load("baseline_results_classical5.npz", allow_pickle=True)
smoke = np.load("qiskit_simulation/qkm_grid_M3.npz", allow_pickle=True)
ml_m3 = np.load("qiskit_simulation/qkm_ml_M3.npz", allow_pickle=True)

r_strong = fm_strong["results"].item()
r_weak = fm_weak["results"].item()
r_base = base5["results"].item()

acc = dict(
    qkm_strong=float(r_strong["quantum"]["acc"]),
    rbf_strong=float(r_strong["classical_subset"]["acc"]),
    c5=float(r_base["RBF-SVM"]["acc"]),
    qkm_weak=float(r_weak["quantum"]["acc"]),
    rbf_weak=float(r_weak["classical_subset"]["acc"]),
    null_strong=float(r_strong["quantum"]["null"]),
    null_base=float(r_base["RBF-SVM"]["null"]),
)
kta = dict(
    qkm_strong=float(r_strong["kta_quantum"]),
    rbf_strong=float(r_strong["kta_classical_subset"]),
    qkm_weak=float(r_weak["kta_quantum"]),
    rbf_weak=float(r_weak["kta_classical_subset"]),
)
ci_qkm_strong = (float(r_strong["quantum"]["ci_lo"]), float(r_strong["quantum"]["ci_hi"]))
gamma_weak = float(r_weak["classical_subset"].get("gamma", 0.01))

feat_strong = [str(f) for f in fm_strong["features"]]
feat_weak = [str(f) for f in fm_weak["features"]]
print("strong feats:", feat_strong, "| weak feats:", feat_weak)
print("acc:", acc)
print("kta:", kta)

# ---------------------------------------------------------------- Fig 1 acc/KTA
fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))

ax = axes[0]
groups = [
    ("强特征 ee+dimer\n(U=0,2, 312点)", acc["rbf_strong"], acc["qkm_strong"], acc["c5"]),
    ("弱特征 weak5\n(全7层U, 1092点)", acc["rbf_weak"], acc["qkm_weak"], acc["c5"]),
]
x = np.arange(len(groups))
w = 0.22
ax.bar(x - w, [g[1] for g in groups], w, label="经典RBF核（同特征）", color=C_C)
ax.bar(x, [g[2] for g in groups], w, label="量子核 QKM", color=C_Q)
ax.bar(x + w, [g[3] for g in groups], w, label="classical5 RBF（上界参照）", color=C_C5)
for xi, g in zip(x, groups):
    for off, v in zip((-w, 0, w), g[1:]):
        ax.text(xi + off, v + 0.012, f"{v*100:.1f}", ha="center", fontsize=10)
ax.axhspan(acc["null_strong"] - 0.067, acc["null_strong"] + 0.067,
           color=C_NULL, alpha=0.18)
ax.text(-0.42, acc["null_strong"], "null≈51%", fontsize=9, color="#333",
        va="center", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
ax.set_xticks(x)
ax.set_xticklabels([g[0] for g in groups], fontsize=11)
ax.set_ylim(0.4, 1.17)
ax.set_ylabel("5-fold CV 平均准确率")
ax.set_title("准确率：量子核 ≈ 同特征经典核，从不超越", fontsize=12.5)
ax.legend(fontsize=9.5, loc="upper center", ncol=2, framealpha=0.95)

ax = axes[1]
x2 = np.arange(2)
kq = [kta["qkm_strong"], kta["qkm_weak"]]
kc = [kta["rbf_strong"], kta["rbf_weak"]]
ax.bar(x2 - 0.18, kc, 0.34, label="经典RBF核", color=C_C)
ax.bar(x2 + 0.18, kq, 0.34, label="量子核 QKM", color=C_Q)
for xi, v in zip(x2 - 0.18, kc):
    ax.text(xi, v + 0.012, f"{v*100:.1f}%", ha="center", fontsize=10)
for xi, v in zip(x2 + 0.18, kq):
    ax.text(xi, v + 0.012, f"{v*100:.1f}%", ha="center", fontsize=10)
ax.set_xticks(x2)
ax.set_xticklabels(["强特征 ee+dimer", "弱特征 weak5"], fontsize=11)
ax.set_ylabel("核-目标对齐 KTA")
ax.set_title("KTA：强特征下经典核与标签对齐更好\n（ee≈完整序参量，RBF 直接吃满）", fontsize=12.5)
ax.legend(fontsize=9.5)
ax.set_ylim(0, 0.92)

fig.suptitle("栏②：量子核分类器 vs 经典核分类器（Havlíček 2019 配方，ZZ 特征图，exact statevector）",
             fontsize=13, y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_qkm_acc_kta.png"), dpi=170, bbox_inches="tight")
plt.close(fig)
print("fig_qkm_acc_kta ✓")

# ---------------------------------------------------------------- Fig 2 决策图
t1 = ml_m3["t1"]
t2 = ml_m3["t2"]
U = ml_m3["U"]
lab = ml_m3["lab"]
pred_q = ml_m3["pred_quantum"]
pred_h = ml_m3["pred_hybrid"]

fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9))
for ax, uval, name in zip(axes, [0.0, 2.0], ["U = 0（spinless 干净参照）", "U = 2（Hubbard 主层）"]):
    m = np.isclose(U, uval)
    correct = pred_q[m] == lab[m]
    wrong = ~correct
    c = np.where(lab[m] == 1, "#C0392B", "#2471A3")
    ax.scatter(t1[m][correct], t2[m][correct], c=c[correct], s=42,
               edgecolors="white", linewidths=0.6, label=None)
    if wrong.any():
        ax.scatter(t1[m][wrong], t2[m][wrong], c=c[wrong], s=95, marker="x",
                   linewidths=2.2, label="错分点")
    xx = np.linspace(0.1, 3.2, 50)
    ax.plot(xx, xx, "--", color="black", lw=1.2, alpha=0.7)
    ax.text(2.6, 2.45, "$t_1=t_2$", rotation=38, fontsize=10, alpha=0.8)
    nerr = int(wrong.sum())
    ax.set_title(f"{name}   QKM 错分 {nerr}/{m.sum()}", fontsize=12)
    ax.set_xlabel("$t_1$")
    ax.set_ylabel("$t_2$")
handles = [
    Patch(color="#C0392B", label="拓扑 (γ_up=π)"),
    Patch(color="#2471A3", label="平庸 (γ_up=0)"),
    Line2D([], [], marker="x", ls="", color="black", markersize=9, label="错分点"),
]
axes[0].legend(handles=handles, fontsize=9.5, loc="upper left")
fig.suptitle("栏② 决策图：量子核预测的相边界贴合 $t_1=t_2$ 解析线（该子集零错分）", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_qkm_decision_map.png"), dpi=170, bbox_inches="tight")
plt.close(fig)
print("fig_qkm_decision_map ✓  (QKM acc on this subset =",
      float((pred_q == lab).mean()), ")")

# ---------------------------------------------------------------- Fig 3 核散点
def col_idx(names, want):
    return [names.index(w) for w in want]

X_feat, _topo = load_aligned()
X_grid, feat_names = build_features_grid(X_feat)   # (13,13,7,5)
# 补列 gap1/gap2/gap3（weak5 特征栈需要），与 qkm_featuremap.py 同源同式
_ent = X_feat["ent_spectra"]
X_grid = np.concatenate([
    X_grid,
    np.stack([_ent[..., 1] - _ent[..., 0],   # gap1 = ε2−ε1
              _ent[..., 2] - _ent[..., 1],   # gap2 = ε3−ε2
              _ent[..., 3] - _ent[..., 2]],  # gap3 = ε4−ε3
             axis=-1),
], axis=-1)
feat_names = feat_names + ["gap1", "gap2", "gap3"]
name_to_i = {n: i for i, n in enumerate(feat_names)}

# 按坐标从 X_grid 检索每个样本的特征行
t1_axis = fm_strong["t1_vals"]
t2_axis = fm_strong["t2_vals"]
U_axis = fm_strong["U_vals"]

def feat_row(npz, names):
    Kq = npz["K_Q"]
    t1v, t2v, Uv = npz["t1"], npz["t2"], npz["U"]
    rows = np.empty((len(t1v), len(names)))
    for k in range(len(t1v)):
        i = int(np.argmin(np.abs(t1_axis - t1v[k])))
        j = int(np.argmin(np.abs(t2_axis - t2v[k])))
        u = int(np.argmin(np.abs(U_axis - Uv[k])))
        rows[k] = [X_grid[i, j, u, name_to_i[n]] for n in names]
    return rows, Kq

rows_s, Kq_s = feat_row(fm_strong, feat_strong)
rows_w, Kq_w = feat_row(fm_weak, feat_weak)

from scipy.spatial.distance import pdist   # noqa: E402

def med_gamma(rows):
    """median heuristic：γ = 1/(2·median‖x−x′‖²)——避免管线 γ 在低维下饱和。"""
    d2 = pdist(rows) ** 2
    return 1.0 / (2.0 * np.median(d2))

fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9))
rng = np.random.default_rng(0)

for ax, rows, Kq, name in zip(
    axes,
    [rows_s, rows_w],
    [Kq_s, Kq_w],
    ["强特征 ee+dimer（U=0,2）", "弱特征 weak5（全7层U）"],
):
    Kc = rbf_matrix(rows, gamma=med_gamma(rows))
    n = len(Kq)
    ii, jj = np.triu_indices(n, k=1)
    sel = rng.choice(len(ii), size=min(6000, len(ii)), replace=False)
    xs = Kc[ii[sel], jj[sel]]
    ys = Kq[ii[sel], jj[sel]]
    ax.scatter(xs, ys, s=6, alpha=0.28, color=C_Q, edgecolors="none")
    r = np.corrcoef(xs, ys)[0, 1]
    ax.text(0.04, 0.74, f"Pearson r = {r:.2f}（γ = median heuristic）\n同一批样本，逐一配对",
            transform=ax.transAxes, fontsize=10.5,
            bbox=dict(boxstyle="round", fc="white", ec="#999", alpha=0.92))
    ax.set_xlabel("经典 RBF 核  k(x,x′)")
    ax.set_ylabel("量子核  K(x,x′)")
    ax.set_title(name, fontsize=12)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)

fig.suptitle("量子核 vs 经典核逐对对照：总体同向相关，差异来自特征图的二阶非线性（分支结构）——判别信息相通", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_qkm_kernel_scatter.png"), dpi=170, bbox_inches="tight")
plt.close(fig)
print("fig_qkm_kernel_scatter ✓")

# ---------------------------------------------------------------- Fig 4 栏③烟测
fig = plt.figure(figsize=(11.8, 4.4))
ax1 = fig.add_axes([0.06, 0.14, 0.38, 0.74])
labels3 = [f"点{k+1}\nU={smoke['U'][k]:.2f}\n$(t_1,t_2)$=({smoke['t1'][k]:.2f},{smoke['t2'][k]:.2f})\n标签 {'拓扑' if smoke['lab'][k]==1 else '平庸'}"
           for k in range(3)]
qs = smoke["Q"]
cols = [C_C5 if q > 0.9 else C_Q for q in qs]
ax1.bar(range(3), qs, 0.55, color=cols)
for k, q in enumerate(qs):
    ax1.text(k, q + 0.02, f"Q={q:.3f}", ha="center", fontsize=11.5)
ax1.axhline(1.0, ls="--", color="#555", lw=1)
ax1.set_xticks(range(3))
ax1.set_xticklabels(labels3, fontsize=9.5)
ax1.set_ylim(0, 1.12)
ax1.set_ylabel("基态逼近质量 Q")
ax1.set_title("DQAP 变分基态烟测（M=3 层，warm-start）", fontsize=12)
ax1.text(0.5, -0.32, "Q=1 即 DQAP 态=精确基态；U≈4 点 Q=0.17 → Hubbard 污染主导，按协议排除；\nU=0 与 U=2.67 点 Q≈1.0 → 取样协议（U=2 主层 + U=0 参照）可行",
         transform=ax1.transAxes, ha="center", fontsize=10, color="#333")

ax2 = fig.add_axes([0.55, 0.14, 0.30, 0.74])
im = ax2.imshow(smoke["K_DQAP"], vmin=0, vmax=1, cmap="RdBu_r")
for a in range(3):
    for b in range(3):
        ax2.text(b, a, f"{smoke['K_DQAP'][a,b]:.2f}", ha="center", va="center",
                 fontsize=10, color="black")
ax2.set_xticks(range(3))
ax2.set_yticks(range(3))
ax2.set_xticklabels(["点1", "点2", "点3"], fontsize=10)
ax2.set_yticklabels(["点1", "点2", "点3"], fontsize=10)
ax2.set_title("DQAP 态保真度核 K_DQAP", fontsize=12)
plt.colorbar(im, ax=ax2, fraction=0.046)

ax3 = fig.add_axes([0.90, 0.05, 0.09, 0.88])
ax3.axis("off")
ax3.text(0.0, 0.72, "进行中", fontsize=13, color="#B7950B", weight="bold")
ax3.text(0.0, 0.30, "服务器 30点×2层\n取样运行\n（U=2 主层 +\nU=0 参照，\n同一批坐标）",
         fontsize=10.5, color="#333")
fig.suptitle("栏③：DQAP 量子生成特征——一个态、多次读出（fidelity 核 / 单点算符 / 关联矩阵）", fontsize=13, y=0.98)
fig.savefig(os.path.join(OUT, "fig_qkm_track3.png"), dpi=170, bbox_inches="tight")
plt.close(fig)
print("fig_qkm_track3 ✓")

# ---------------------------------------------------------------- 汇总 md
md = f"""# 三栏对决数字汇总（report_final）

生成：report_qkm.py（只读既有 npz，无重训练）

## 栏① 经典特征 + RBF-SVM（baseline_results_classical5.npz）
- classical5（gap4/ee/dimer/s_occ/lam_half）：**acc = 100%**（95% CI [99.65, 100]，1092/1092），null = {acc['null_base']*100:.1f}%
- 单特征 ee 独自 100%（ES 熵 ≈ 完整序参量：平庸 ≈0.45 / 拓扑 ≈1.90）；KTA(classical5) = 62.44%

## 栏② 经典特征 → ZZ 特征图 → 量子核 SVM
强特征组（{feat_strong}，U∈{{0,3}}，312 点）：
- QKM acc = {acc['qkm_strong']*100:.1f}%（CI [{ci_qkm_strong[0]*100:.1f}, {ci_qkm_strong[1]*100:.1f}]），同特征 RBF = {acc['rbf_strong']*100:.1f}%，null = {acc['null_strong']*100:.1f}%
- KTA：QKM {kta['qkm_strong']*100:.1f}% vs RBF {kta['rbf_strong']*100:.1f}%

弱特征组（{feat_weak}，全 7 层 U，1092 点，encoding π/2·tanh(std), depth=1, linear）：
- QKM acc = {acc['qkm_weak']*100:.1f}%，同特征 RBF = {acc['rbf_weak']*100:.1f}%，classical5 RBF = 100%
- KTA：QKM {kta['qkm_weak']*100:.1f}% vs RBF {kta['rbf_weak']*100:.1f}%

**读法**：同特征下量子核 ≈ 经典核、从不超越；与 Huang–Kueng–Preskill PRL 2021（经典数据 → 量子无指数优势界）与 Bowles–Ahmed–Schuld 2024（QML benchmark 系统性偏倚）一致。Claim 锁死 = “量子核携带同等定相信息 + 可硬件化”，非“量子赢经典”。

## 栏③ DQAP 量子生成特征（qkm_grid_M3.npz 烟测 3 点）
- U=0 → Q=1.000；U=2.67 → Q≈1.000；U=4 → Q=0.172（Hubbard 污染，协议排除）
- 取样协议（2026-08-14 定案）：U=2 主层 + U=0 参照、每层 30 点、同一批 (t1,t2) 坐标；**服务器运行中**
- 一个态多次读出：fidelity 核 / ⟨Z⟩ / ⟨n⟩ / 关联矩阵；协议硬件无关、可迁移真机

## 决策图（qkm_ml_M3.npz 旧口径 312 点）
- QKM 在该子集 acc = {(pred_q == lab).mean()*100:.1f}%，相边界贴合 t1=t2 线
"""

with open(os.path.join(OUT, "summary_three_tracks.md"), "w", encoding="utf-8") as f:
    f.write(md)
print("summary_three_tracks.md ✓")
print("ALL DONE →", OUT)
