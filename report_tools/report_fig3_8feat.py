#!/usr/bin/env python3
"""report_fig3_8feat.py — fig3 的 8 特征变体：整体 8 特征 RBF-SVM acc + KTA

特征栈与 QKM.py 扩展栈同源同序：
    gap4, gap3, gap2, gap1, dimer, ee, s_occ, lam_half
    （gap_k = ε_{k+1} − ε_k，ε 为中点切割纠缠谱，SVD 降序 → ε 升序；
      其中 gap1 即"纠缠谱能量首缝"）

协议与 report_classical5.py 的 fig3 完全一致（保证与 classical5 可比）：
    acc  = tune_cv_rbf（γ×C 网格 + 分层 5 折，StandardScaler 训练折内拟合）
    KTA  = 全量标准化特征、按 tune 出的 γ 建 RBF 核，双中心化后与 yyᵀ 对齐
验证：逐折 acc、同 γ 的 shuffle-null（acc 与 KTA 各 10 次，seed 固定）、Wilson CI。

输出：report_classical5/fig3_diagnostics_8feat.png（不覆盖原 fig3_diagnostics.png）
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
from sklearn.preprocessing import StandardScaler

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 仓库根（脚本已移入 report_tools/）
os.chdir(_HERE)
sys.path.insert(0, _HERE)

from baseline_ml import build_features_grid, load_aligned
from kernel_ml_utils import tune_cv_rbf, run_cv_rbf, kta, rbf_matrix, binom_ci

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = os.path.join(_HERE, "report_classical5")
os.makedirs(OUT_DIR, exist_ok=True)

# ── 8 特征栈（与 QKM.py 扩展栈同源同序）──
feat_npz, topo = load_aligned()
X5, names5 = build_features_grid(feat_npz)          # (13,13,7,5): gap4/ee/dimer/s_occ/lam_half
ent = feat_npz["ent_spectra"]                        # ε 升序，n_max=20 补零
X8_grid = np.concatenate([
    X5,
    np.stack([ent[..., 1] - ent[..., 0],   # gap1 = ε2−ε1（纠缠谱能量首缝）
              ent[..., 2] - ent[..., 1],   # gap2 = ε3−ε2
              ent[..., 3] - ent[..., 2]],  # gap3 = ε4−ε3
             axis=-1),
], axis=-1)
NAMES8 = names5 + ["gap1", "gap2", "gap3"]
ORDER8 = [NAMES8.index(n) for n in
          ["gap4", "gap3", "gap2", "gap1", "dimer", "ee", "s_occ", "lam_half"]]
X8_grid = X8_grid[..., ORDER8]

label = topo["label"]
mask = ((label == 0) | (label == 1)).reshape(-1)
X8 = X8_grid.reshape(-1, X8_grid.shape[-1])[mask]
y = label.reshape(-1)[mask].astype(int)

# ── 口径断言：特征栈真的 8 列、样本真的 1092 ──
assert X8.shape == (1092, 8), f"X8.shape = {X8.shape}，应为 (1092, 8)"
assert set(np.unique(y)) == {0, 1}
print(f"特征栈（{X8.shape[1]} 列）: {[NAMES8[i] for i in ORDER8]}")
print(f"样本: {len(y)}（triv {(y==0).sum()} / topo {(y==1).sum()}，"
      f"剔除 {int((~mask).sum())} 个临界带点）")

# ── 与 fig3 同协议：γ×C 网格 + 分层 5 折 ──
acc8, gamma_best, C_best, correct, total = tune_cv_rbf(X8, y)
ci_lo, ci_hi = binom_ci(correct, total)

# 逐折 acc（确认 100% 不是均值巧合）
_, _, _, fold_accs = run_cv_rbf(X8, y, gamma_best, C=C_best)

# KTA（全量标准化 + tune 出的 γ）
sc = StandardScaler().fit(X8)
K8 = rbf_matrix(sc.transform(X8), gamma=gamma_best)
kta8 = kta(K8, y)

# ── 同 γ 的 shuffle-null（10 次，seed 固定）──
rng = np.random.default_rng(42)
null_accs, null_ktas = [], []
for _ in range(10):
    y_sh = rng.permutation(y)
    a_sh, _, _, _ = run_cv_rbf(X8, y_sh, gamma=gamma_best, C=C_best)
    null_accs.append(a_sh)
    null_ktas.append(kta(K8, y_sh))

print(f"\n整体 8 特征 RBF-SVM: acc = {acc8:.2%} ({correct}/{total}) "
      f"@ γ={gamma_best}, C={C_best}")
print(f"  95% Wilson CI: [{ci_lo:.2%}, {ci_hi:.2%}]")
print(f"  逐折 acc: {[f'{a:.2%}' for a in fold_accs]}")
print(f"  shuffle-null acc (10次): {np.mean(null_accs):.2%} ± {np.std(null_accs):.2%}")
print(f"整体 8 特征 KTA = {kta8:.4f}"
      f"  |  KTA-null (10次): {np.mean(null_ktas):+.4f} ± {np.std(null_ktas):.4f}")
print(f"  对照 classical5 整体: acc 100%, KTA 0.6244")

# ── 画图：只放 acc 和 KTA ──
fig, ax = plt.subplots(figsize=(5.4, 4.8))
ax.bar([0, 1], [acc8 * 100, kta8 * 100], width=0.5, color=["#4472c4", "#ed7d31"])
ax.text(0, acc8 * 100 + 2, f"{acc8:.2%}", ha="center", fontsize=12, fontweight="bold")
ax.text(1, kta8 * 100 + 2, f"{kta8:.3f}", ha="center", fontsize=12, fontweight="bold")
ax.axhline(51.4, color="#C0392B", lw=1.4, ls="--",
           label=f"shuffle-null {np.mean(null_accs):.1%}")
ax.set_xticks([0, 1])
ax.set_xticklabels(["整体 acc\n(RBF-SVM, 5-fold CV)", "整体 KTA ×100"], fontsize=11)
ax.set_ylim(0, 112)
ax.set_ylabel("%")
ax.set_title("整体 8 特征 kernel 诊断（classical8）\n"
             f"（gap1-4 / dimer / ee / s_occ / lam_half，γ={gamma_best}, C={C_best}）",
             fontsize=11)
ax.legend(frameon=False, fontsize=9, loc="upper right")
plt.tight_layout()
out = os.path.join(OUT_DIR, "fig3_diagnostics_8feat.png")
fig.savefig(out, dpi=160)
plt.close(fig)
print("saved →", out)
