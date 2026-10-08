#!/usr/bin/env python3
"""
qkm_ml.py — QKM 三栏对决（memory: gap4-classical-baseline §kernel 融合设计）
============================================================================
对同一批 (t1,t2,U) 点（qkm_grid_features.py 产出的 DQAP 态 fidelity kernel）
跑三个 SVM 栏（同点同协议 → 直接可比的 ablation）：

    ① classical-only   RBF-SVM on 5 个经典多体标量（与量子同点，经 idx 对齐）
    ② quantum-only     precomputed-SVM on K_DQAP（fidelity kernel）
    ③ hybrid           K_hyb(w) = w·K̂_Q + (1−w)·K̂_C
                       （各自 Frobenius 归一化，w 在数据上 CV 选）

诊断输出：PSD 数值检查 / 中心化 KTA（K_Q vs K_C 各分量）/ 三栏消融 + Wilson CI
        / 决策图数据（预测标签写回 (t1,t2) 平面逐 U 层）。

损失轴（每次运行都跑，2026-09-18 新增）：
    三栏的损失函数此前一直是 hinge（SVM）。这里对 ① ② ③ **各跑一遍 KRR**
    （平方损失，闭式解 a=(K+αI)^{-1}(y−ȳ) 后取阈值）——同核、同 fold、同标准化，
    只换损失。三栏一起换 → 损失轴与"经典/量子/混合"轴正交，对照不错位；
    若三栏的 KRR 都落在各自 SVM 的 Wilson CI 内，则"核家族无关"升级为
    "模型家族无关"。注意 KRR 调坏会制造**假的量子优势**（88.65 伪影的镜像）
    → α/γ 一律折内 CV 选，且与 SVM 用同一套"全量 CV 选参 -> 报该配置 CV acc"协议。

数据来源（无污染设计，勿破坏）：
    特征① = ssh_dataset_L8_labelgrid.npz（OBC ED 多体量）
    特征② = qkm_grid_M{M}.npz          （DQAP 电路态）
    标签   = topo_dataset_full.npz      （PBC/TBC γ_up，唯一标签来源）
三次计算完全独立，只共享 (t1,t2,U) 坐标。单粒子不变量（zak/winding）一律排除。

用法：
    python qkm_ml.py                     # 读 qkm_grid_M3.npz（默认 M=3）
    python qkm_ml.py --M 2 --grid qkm_grid_M2.npz
输出：控制台三栏表 + qkm_ml_M{M}.npz（含决策图数据）。
"""

import argparse
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.dirname(_HERE)
for p in (_HERE, _DATA):
    if p not in sys.path:
        sys.path.insert(0, p)

from baseline_ml import build_features_grid, FEATURE_NAMES_5
from kernel_ml_utils import (
    binom_ci, frob_normalize, hybrid_kernel, krr_fit_predict, kta, psd_min_eig,
    rbf_matrix, run_cv_krr_precomputed, run_cv_krr_rbf,
    run_cv_precomputed, run_cv_rbf, shuffle_null,
    tune_cv_krr_precomputed, tune_cv_krr_rbf,
    tune_cv_precomputed, tune_cv_rbf, C_GRID, W_GRID,
)

LABEL_NPZ = os.path.join(_DATA, "topo_dataset_full.npz")
FEAT_NPZ = os.path.join(_DATA, "ssh_dataset_L8_labelgrid.npz")
OUT_TMPL = os.path.join(_HERE, "qkm_ml_M{M}.npz")
N_SHUFFLE = 5           # null 打乱次数（同 baseline_ml.py / qkm_featuremap.py）


def _ci_overlap(a, b):
    """两个 (lo, hi) Wilson 区间是否交叠。判定"差异显著"用交叠说话，
    不凭"看着高"下结论（本项目已吃过 88.65 伪影的亏）。"""
    return (a[0] <= b[1]) and (b[0] <= a[1])


# ── 加载 + 对齐 ───────────────────────────────────────────────────────
def load_and_align(qkm_path):
    """读 qkm npz + 标签 npz + ssh npz；经典特征按 qkm idx（13×13×7 C 序
    扁平索引）坐标对齐。返回 (K_Q, X_C, y, coords)。"""
    q = np.load(qkm_path)
    topo = np.load(LABEL_NPZ)
    feat = np.load(FEAT_NPZ)

    # 轴对账（L 口径坑：ssh_model L=8 site vs topo L=4 cell=8 sites）
    assert np.allclose(q["t1_vals"], topo["t1_vals"]), "qkm 与标签 t1 轴不对齐"
    assert np.allclose(q["t2_vals"], topo["t2_vals"]), "qkm 与标签 t2 轴不对齐"
    assert np.allclose(q["U_vals"], topo["U_vals"]), "qkm 与标签 U 轴不对齐"

    K_Q = np.asarray(q["K_DQAP"], dtype=float)
    y = np.asarray(q["lab"], dtype=int)

    # 经典特征网格 → 按 qkm idx 对齐（同一坐标点，无重算、无新线路）
    X_grid, names = build_features_grid(feat)
    X_C = X_grid.reshape(-1, X_grid.shape[-1])[q["idx"]]

    coords = dict(t1=np.asarray(q["t1"], float),
                  t2=np.asarray(q["t2"], float),
                  U=np.asarray(q["U"], float))
    return K_Q, X_C, y, coords, names


# ── 决策图数据（画回 (t1,t2) 平面逐 U 层）─────────────────────────────
def decision_predict(K, y, C, seed=42):
    """在整核上训一个 precomputed-SVM（超参已由 CV 选定），预测所有点，
    返回 (pred, acc)。注：这是对已有 n 点的重构预测，供画决策边界用。"""
    clf = SVC(kernel="precomputed", C=C)
    clf.fit(K, y)
    pred = clf.predict(K)
    return pred, float(np.mean(pred == y))


def decision_predict_krr(K, y, alpha, seed=42):
    """KRR 版决策图预测（闭式解，无迭代）。阈值规则与
    kernel_ml_utils._krr_pred_to_label 一致：f>0 -> 1(topo)，否则 0。"""
    pred = np.asarray(krr_fit_predict(K, y, K, alpha=alpha), dtype=float)
    lab = (pred > 0.0).astype(int)
    return lab, float(np.mean(lab == y))


# ── 主流程 ────────────────────────────────────────────────────────────
def main(M=3, qkm_path=None, seed=42):
    qkm_path = qkm_path or os.path.join(_HERE, f"qkm_grid_M{M}.npz")
    out_npz = OUT_TMPL.format(M=M)

    print("=" * 78)
    print(f"QKM 三栏对决 — qkm_grid_M{M}  |  特征：K_DQAP fidelity + "
          f"{len(FEATURE_NAMES_5)} 个经典多体标量")
    print("=" * 78)

    K_Q, X_C, y, coords, names = load_and_align(qkm_path)
    n = len(y)
    print(f"[1] 对齐：{n} 点（triv={int((y==0).sum())} "
          f"topo={int((y==1).sum())}）  经典特征按 idx 坐标对齐 ✓")

    # ── 诊断 1：PSD ──────────────────────────────────────────────────
    print(f"\n[2] PSD 检查（应 ≥ −1e-9）")
    for lbl, K in [("K_Q", K_Q)]:
        print(f"  {lbl:<6} min_eig = {psd_min_eig(K):+.3e}")

    # ── 栏 ① classical-only ─────────────────────────────────────────
    print(f"\n[3] 栏① 经典-only：RBF-SVM on {X_C.shape[1]} 标量")
    b1 = tune_cv_rbf(X_C, y, seed=seed)
    acc1, g1, C1, cor1, tot1 = b1
    lo1, hi1 = binom_ci(cor1, tot1)
    print(f"  acc={acc1*100:6.1f}%  CI=[{lo1*100:5.1f},{hi1*100:5.1f}]  "
          f"(γ={g1}, C={C1})")
    k1 = tune_cv_krr_rbf(X_C, y, seed=seed)        # 同核换损失（平方损失，闭式解）
    acc1k, g1k, a1k, cor1k, tot1k = k1
    lo1k, hi1k = binom_ci(cor1k, tot1k)
    print(f"  KRR acc={acc1k*100:6.1f}%  CI=[{lo1k*100:5.1f},{hi1k*100:5.1f}]  "
          f"(γ={g1k}, α={a1k})")

    # 经典 K_C（全量标准化 + 栏①最佳 γ），供 KTA 与混合用
    from sklearn.preprocessing import StandardScaler
    Xc = StandardScaler().fit(X_C).transform(X_C)
    K_C = rbf_matrix(Xc, gamma=g1)

    # ── 栏 ② quantum-only ───────────────────────────────────────────
    print(f"\n[4] 栏② 量子-only：precomputed-SVM on K_DQAP")
    b2 = tune_cv_precomputed(K_Q, y, seed=seed)
    acc2, C2, cor2, tot2 = b2
    lo2, hi2 = binom_ci(cor2, tot2)
    print(f"  acc={acc2*100:6.1f}%  CI=[{lo2*100:5.1f},{hi2*100:5.1f}]  "
          f"(C={C2})")
    k2 = tune_cv_krr_precomputed(K_Q, y, seed=seed)   # 同核换损失
    acc2k, a2k, cor2k, tot2k = k2
    lo2k, hi2k = binom_ci(cor2k, tot2k)
    print(f"  KRR acc={acc2k*100:6.1f}%  CI=[{lo2k*100:5.1f},{hi2k*100:5.1f}]  "
          f"(α={a2k})")

    # ── 栏 ③ hybrid ─────────────────────────────────────────────────
    print(f"\n[5] 栏③ 混合：K_hyb(w)=w·K̂_Q+(1−w)·K̂_C，w∈{W_GRID}")
    best_w = None
    best_wk = None
    for w in W_GRID:
        K_h = hybrid_kernel(K_Q, K_C, w)
        acc_w, C_w, cor_w, tot_w = tune_cv_precomputed(K_h, y, seed=seed)
        acc_wk, a_wk, cor_wk, tot_wk = tune_cv_krr_precomputed(K_h, y, seed=seed)
        lo_w, hi_w = binom_ci(cor_w, tot_w)
        print(f"  w={w:4.2f}  SVM {acc_w*100:6.1f}% CI=[{lo_w*100:5.1f},"
              f"{hi_w*100:5.1f}] (C={C_w})   KRR {acc_wk*100:6.1f}% "
              f"(α={a_wk})   min_eig={psd_min_eig(K_h):+.2e}")
        if best_w is None or acc_w > best_w[0]:
            best_w = (acc_w, w, C_w, cor_w, tot_w)
        if best_wk is None or acc_wk > best_wk[0]:
            best_wk = (acc_wk, w, a_wk, cor_wk, tot_wk)
    acc3, w3, C3, cor3, tot3 = best_w
    lo3, hi3 = binom_ci(cor3, tot3)
    acc3k, w3k, a3k, cor3k, tot3k = best_wk
    lo3k, hi3k = binom_ci(cor3k, tot3k)

    # ── 诊断 2：KTA ──────────────────────────────────────────────────
    print(f"\n[6] KTA（中心化，SVM 前先看哪个源真带相变信息）")
    for lbl, K in [("K_Q", K_Q), ("K_C(经典5)", K_C)]:
        print(f"  {lbl:<12} A = {kta(K, y):+.4f}")
    for i, name in enumerate(names):
        a = Xc[:, i].reshape(-1, 1)
        print(f"  K_C[{name:<6}]  A = {kta(rbf_matrix(a, gamma=g1), y):+.4f}")

    # ── 三栏消融表 ──────────────────────────────────────────────────
    print(f"\n[7] 三栏消融（同 {n} 点、同 5-fold 协议）")
    print("-" * 62)
    rows = [
        ("① 经典-only", acc1, lo1, hi1),
        ("② 量子-only", acc2, lo2, hi2),
        ("③ 混合(w=%.2f)" % w3, acc3, lo3, hi3),
    ]
    for name, a, lo, hi in rows:
        flag = ""
        if name.startswith("③"):
            better = max(acc1, acc2)
            flag = "  ✓ 赢过更好单侧" if a > better else "  ✗ 未赢更好单侧"
        print(f"  {name:<16} acc={a*100:6.1f}%  "
              f"CI=[{lo*100:5.1f},{hi*100:5.1f}]{flag}")
    print("-" * 62)
    print(f"  [判定] 混合须显著赢过更好单侧（CI 不交叠），否则这层复杂度不值")
    print(f"  [框架] gap4=69.5% 是 QKM 参照线；经典多特征=上界参照非栏")

    # ── [8] 损失轴对决：三栏各换一次损失（SVM hinge vs KRR 平方）────────
    run_fn_k = lambda y2, seed: run_cv_krr_precomputed(K_Q, y2, alpha=a2k,
                                                       seed=seed)[0]
    null_mk, null_lok, null_hik = shuffle_null(run_fn_k, y, N_SHUFFLE)
    print(f"\n[8] 损失轴对决（同核 / 同 fold / 同标准化，只换损失）")
    print("-" * 62)
    axis = [("① 经典-only", acc1, (lo1, hi1), acc1k, (lo1k, hi1k),
             f"γ={g1},C={C1}", f"γ={g1k},α={a1k}"),
            ("② 量子-only", acc2, (lo2, hi2), acc2k, (lo2k, hi2k),
             f"C={C2}", f"α={a2k}"),
            (f"③ 混合(w={w3k:.2f})", acc3, (lo3, hi3), acc3k, (lo3k, hi3k),
             f"w={w3},C={C3}", f"w={w3k},α={a3k}")]
    for tag, a_s, ci_s, a_k, ci_k, hp_s, hp_k in axis:
        print(f"  {tag:<16} SVM {a_s*100:6.1f}%  KRR {a_k*100:6.1f}%  "
              f"Δ={(a_k-a_s)*100:+5.1f}%  "
              f"{'CI 交叠' if _ci_overlap(ci_s, ci_k) else 'CI 不交叠'}")
        print(f"  {'':<16} ({hp_s})  vs  ({hp_k})")
    print(f"  null(KRR, ②量子核)  {null_mk*100:6.1f}%±2σ  "
          f"[{null_lok*100:5.1f},{null_hik*100:5.1f}]")
    ov_all = (_ci_overlap((lo1, hi1), (lo1k, hi1k))
              and _ci_overlap((lo2, hi2), (lo2k, hi2k))
              and _ci_overlap((lo3, hi3), (lo3k, hi3k)))
    print("  [损失轴] " + ("三栏 CI 全部交叠 -> 天花板非 SVM-specific"
                          "（核家族无关 -> 模型家族无关）" if ov_all else
                          "有不交叠项 -> 先复核两侧调参（C/γ/α）再解释"))
    print("-" * 62)

    # ── 决策图数据 ──────────────────────────────────────────────────
    pred2, _ = decision_predict(K_Q, y, C2, seed=seed)
    pred3, _ = decision_predict(hybrid_kernel(K_Q, K_C, w3), y, C3, seed=seed)
    pred3k, _ = decision_predict_krr(hybrid_kernel(K_Q, K_C, w3k), y, a3k)
    out = dict(M=M, n=int(n),
               t1=coords["t1"], t2=coords["t2"], U=coords["U"], lab=y,
               pred_quantum=pred2, pred_hybrid=pred3, pred_hybrid_krr=pred3k,
               acc_krr_classical=acc1k, acc_krr_quantum=acc2k,
               acc_krr_hybrid=acc3k,
               results=dict(
                   classical=dict(acc=acc1, ci_lo=lo1, ci_hi=hi1, gamma=g1, C=C1),
                   quantum=dict(acc=acc2, ci_lo=lo2, ci_hi=hi2, C=C2),
                   hybrid=dict(acc=acc3, ci_lo=lo3, ci_hi=hi3, w=w3, C=C3),
                   krr_classical=dict(acc=acc1k, ci_lo=lo1k, ci_hi=hi1k,
                                      gamma=g1k, alpha=a1k),
                   krr_quantum=dict(acc=acc2k, ci_lo=lo2k, ci_hi=hi2k, alpha=a2k,
                                    null=null_mk, null_lo=null_lok,
                                    null_hi=null_hik),
                   krr_hybrid=dict(acc=acc3k, ci_lo=lo3k, ci_hi=hi3k, w=w3k,
                                   alpha=a3k),
                   kta_quantum=kta(K_Q, y), kta_classical=kta(K_C, y),
                   loss_axis=dict(ci_overlap_all=bool(ov_all),
                                  delta_classical=float(acc1k - acc1),
                                  delta_quantum=float(acc2k - acc2),
                                  delta_hybrid=float(acc3k - acc3))))
    np.savez(out_npz, **out)
    print(f"\n决策图数据 + 结果已存 {os.path.abspath(out_npz)}"
          f"（t1/t2/U/lab/pred_quantum/pred_hybrid，画 (t1,t2) 逐 U 层）")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--M", type=int, default=3)
    p.add_argument("--grid", type=str, default=None,
                   help="显式指定 qkm npz 路径（默认 qkm_grid_M{M}.npz）")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    main(M=args.M, qkm_path=args.grid, seed=args.seed)
