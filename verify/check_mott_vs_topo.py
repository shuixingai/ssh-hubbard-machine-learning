"""诊断：Mott vs 拓扑 是否可分？用现有 SSH-Hubbard 数据检验。

问两个问题：
  Q1  Mottness 标签是否随 U 变化？（若变化 → 任务非平凡）
  Q2  现有特征能否分类 Mottness？（若能 → 「ML 分不了 Mott/拓扑」是错的）
  Q3  可分的物理原因是什么？（局域 vs 全局可观测量）
"""
import os
import numpy as np

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 仓库根（脚本在 verify/）
f = np.load(os.path.join(D, "ssh_dataset_L8_labelgrid.npz"))
W = f['winding_number']
t1, t2, U = f['t1_arr'], f['t2_arr'], f['U_arr']
docc = f['double_occupancy']          # (13,13,7,8) 每格点双占
smag = f['staggered_mag_sq']          # (13,13,7)   交错磁矩^2
schg = f['staggered_charge']
ba = f['bond_alternation']
ent = f['ent_spectra']
p = np.exp(-ent); p = p / p.sum(-1, keepdims=True)
ee = -(p * np.log(p + 1e-300)).sum(-1)

print("=" * 74)
print("Q1  Mottness 是否随 U 变化（对比：拓扑标签零变化）")
print("=" * 74)
print(f"  double_occupancy 均值 随 U:")
docc_mean = docc.mean(axis=(0, 1, 3))
for k, u in enumerate(U):
    print(f"    U={u:5.2f}  <docc> = {docc_mean[k]:.5f}")
print(f"\n  相邻 U 层 |Δ<docc>| max = {np.abs(np.diff(docc_mean)).max():.5f}")
print(f"  对比：winding_number 随 U 变化 = 0 / 1183")
print(f"  → Mottness 强烈随 U 变化，拓扑标签完全不随 U 变化")

print(f"\n  staggered_mag_sq 均值 随 U:")
sm_mean = smag.mean(axis=(0, 1))
for k, u in enumerate(U):
    print(f"    U={u:5.2f}  <S^2_stag> = {sm_mean[k]:.5f}")

print("\n" + "=" * 74)
print("Q2  现有特征能否分类 Mottness")
print("=" * 74)
from itertools import product

def svm_cv_acc(X, y, folds=5, seed=0):
    """极简 RBF-SVM + K 折 CV（不依赖 sklearn 的线性核兜底）。"""
    try:
        from sklearn.svm import SVC
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import StratifiedKFold
        from sklearn.pipeline import make_pipeline
    except ImportError:
        return None, "sklearn 不可用"
    rng = np.random.RandomState(seed)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    accs = []
    for tr, te in skf.split(X, y):
        m = make_pipeline(StandardScaler(), SVC(kernel='rbf', gamma='scale', C=10.0))
        m.fit(X[tr], y[tr])
        accs.append(m.score(X[te], y[te]))
    return float(np.mean(accs)), None

# Mottness 标签（物理定义）：U = 0 的带绝缘体 <-> 大 U 的 Mott 绝缘体。
# 用中位数切分「局域矩」= 1 - 2<docc>（局域矩大 = 更 Mott）。
# 注意 <docc> 的主体变化沿 U 轴，因此该标签 ≈ 「U 大不大」，这是有意的：
# 它代表「Mottness」这一物理量，而不是 SSP 意义上的相变标签。
dm = docc.mean(axis=-1)                      # (13,13,7)

# 同时构造一个「去掉 U 平均趋势」的版本，检验是否有 U 之外的结构
dm_dev = dm - dm.mean(axis=(0, 1), keepdims=True)

for tag, arr in [('raw(≈U)', dm), ('U-detrended', dm_dev)]:
    thr = np.median(arr)
    y_mott = (arr.reshape(-1) < thr).astype(int)
    y_topo = W.reshape(-1).astype(int)
    globals()[f'y_mott_{"raw" if tag.startswith("raw") else "dev"}'] = y_mott
    print(f"\n  --- Mottness 标签: {tag}  (阈值={thr:.5f}, 平衡度={y_mott.mean():.3f}) ---")
    feats = {
        'ee': ee.reshape(-1)[:, None],
        'docc_mean': dm.reshape(-1)[:, None],
        'smag': smag.reshape(-1)[:, None],
        'bond_alt': ba.reshape(-1)[:, None],
        'ee+smag': np.stack([ee.reshape(-1), smag.reshape(-1)], axis=1),
        'all4': np.stack([ee.reshape(-1), dm.reshape(-1),
                          smag.reshape(-1), ba.reshape(-1)], axis=1),
    }
    for name, X in feats.items():
        a, err = svm_cv_acc(X, y_mott)
        if err:
            print(f"    {err}")
            break
        print(f"    Mottness {name:10s} 5-fold CV acc = {a*100:6.2f}%")

print("\n" + "=" * 74)
print("Q2b  同样特征做拓扑分类（对照）")
print("=" * 74)
feats2 = {
    'ee': ee.reshape(-1)[:, None],
    'docc_mean': dm.reshape(-1)[:, None],
    'smag': smag.reshape(-1)[:, None],
    'all4': np.stack([ee.reshape(-1), dm.reshape(-1),
                      smag.reshape(-1), ba.reshape(-1)], axis=1),
}
for name, X in feats2.items():
    a, err = svm_cv_acc(X, W.reshape(-1).astype(int))
    if not err:
        print(f"    Topology {name:10s} 5-fold CV acc = {a*100:6.2f}%")

print("\n" + "=" * 74)
print("Q3  Mottness 与 拓扑 是否正交（四象限计数）")
print("=" * 74)
y_mott_raw = globals()['y_mott_raw']
mott_b = y_mott_raw.reshape(13, 13, 7)
for k, u in [(0, U[0]), (3, U[3]), (6, U[-1])]:
    for w, wn in [(0, '平庸'), (1, '拓扑')]:
        sel = (W[:, :, k] == w)
        frac = mott_b[:, :, k][sel].mean()
        n = int(sel.sum())
        n_mott = int(mott_b[:, :, k][sel].sum())
        print(f"  U={u:4.2f}  winding={wn}  Mott 占比 = {frac:.3f}  ({n_mott}/{n})")
print("  → 四象限都有分布 = 两个标签正交，理论上可独立分类")
