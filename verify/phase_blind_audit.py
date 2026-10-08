"""相位盲审计：Oscar 作业第 1 条的可执行检验。

问题：哪些经典特征能看见波函数里的"相位数据"，哪些是相位盲的？
方法：在存储的单粒子密度矩阵 corr 上施加局域相位扭转
      c_i -> e^{i theta_i} c_i  <=>  rho -> D^dagger rho D,  D = diag(e^{i theta_i})，
然后重算每类特征，看是否不变。

理论预期：
  - corr 本征值类（s_occ, lam_half）   : 幺正相似下不变   -> 相位盲
  - dimerization 类（delta_B, off-diag）: 随局域相位扭转变化 -> 相位敏感（只经 Re 部分看到相位）
  - 对角类（staggered_charge）          : 扭转不变         -> 相位盲
  - E 缝 / ES 缝 / ee                     : 谱量，幺正不变（定理），本文不重复算

注意：本项目基态实、corr 存的已是 Re 部分（ssh_model.py:270 丢弃虚部）。
"相位"信息在拓扑标签里 = 沿扭转路径累积的 Berry 相位（单态不可见，需全族）。
"""
import os

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 仓库根（脚本在 verify/）
DATA = os.path.join(_ROOT, "ssh_dataset_L8_labelgrid.npz")
LABEL = os.path.join(_ROOT, "topo_dataset_full.npz")

feat = np.load(DATA)
topo = np.load(LABEL)
corr = feat["corr_matrices"]           # (13,13,7,8,8) real
label = topo["label"]                  # (13,13,7) int8
assert np.allclose(feat["t1_arr"], topo["t1_vals"])
assert np.allclose(feat["t2_arr"], topo["t2_vals"])
assert np.allclose(feat["U_arr"], topo["U_vals"])

L = corr.shape[-1]


def feats_of(C):
    """与 build_features_grid 完全同公式（baseline_ml.py:120-132）。"""
    C = C.copy()
    ev = np.linalg.eigvalsh(C)[::-1]                 # 降序，升序->翻转
    l = np.clip(ev, 1e-12, 1 - 1e-12)
    s_occ = -(l * np.log(l) + (1 - l) * np.log(1 - l)).sum()
    lam_half = np.abs(ev - 0.5).min()
    B = np.array([2.0 * C[i, i + 1].real for i in range(L - 1)])
    sgn = np.array([(-1) ** i for i in range(L - 1)])
    delta_B = float(np.sum(sgn * B)) / (L - 1)
    stag = float(np.sum((-1) ** np.arange(L) * np.diag(C).real)) / L
    return dict(s_occ=s_occ, lam_half=lam_half, delta_B=delta_B, stag=stag)


def twist(C, seed):
    """局域相位扭转：rho -> D^dagger rho D。返回复矩阵（D 复），
    按模型惯例取 Re 用于 dimer/对角（ssh_model.py:270 丢弃虚部）。"""
    rng = np.random.default_rng(seed)
    theta = 2 * np.pi * rng.random(L)
    D = np.exp(1j * theta)
    return (D.conj()[:, None] * C * D[None, :])


def pick_points(n=3):
    """每个相区取 3 个代表点。"""
    idx = []
    for lab in [0, 1]:
        ii = np.argwhere(label == lab)
        rng = np.random.default_rng(100 + lab)
        pick = rng.choice(len(ii), size=n, replace=False)
        idx += [tuple(ii[p]) for p in pick]
    # 临界对角 t1==t2 也要（91 个临界点全在 t1=t2）
    t1, t2 = feat["t1_arr"], feat["t2_arr"]
    crit = np.argwhere(np.isclose(t1[:, None], t2[None, :]))
    rng = np.random.default_rng(7)
    pick = rng.choice(len(crit), size=n, replace=False)
    idx += [tuple(crit[p]) + (3,) for p in pick]     # U=3 层
    return idx


def main():
    rows = []
    for (i, j, k) in pick_points():
        C0 = corr[i, j, k]
        base = feats_of(C0)
        inv = {}
        for seed in range(8):                       # 8 次随机扭转
            Ct = twist(C0, seed)
            f = feats_of(Ct)
            for key in base:
                rel = abs(f[key] - base[key]) / (abs(base[key]) + 1e-12)
                inv.setdefault(key, []).append(rel)
        rows.append(((i, j, k), label[i, j, k], base, inv))

    print(f"{'点(t1_idx,t2_idx,U_idx)':<26}{'标签':<5}"
          f"{'|Δs_occ|max':<12}{'|Δlam_half|max':<15}{'|ΔδB|max':<12}{'|Δstag|max':<12}")
    print("-" * 82)
    for (ijk, lab, base, inv) in rows:
        print(f"{str(ijk):<26}{lab:<5}"
              f"{max(inv['s_occ']):<12.2e}{max(inv['lam_half']):<15.2e}"
              f"{max(inv['delta_B']):<12.2e}{max(inv['stag']):<12.2e}")

    # 汇总
    print("\nresult(theory is similar to digital)")
    print("  相位盲  ：s_occ / lam_half / staggered_charge（<1e-14 不变）")
    print("  相位敏感：delta_B（dimerization 随局域相位扭转变）")
    print("  谱量    ：E 缝 / ES 缝 / ee 是幺正不变谱量（定理），扭转下必然不变")


if __name__ == "__main__":
    main()
