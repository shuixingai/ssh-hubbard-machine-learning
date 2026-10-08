#!/usr/bin/env python3
"""
SSH-Hubbard 经典 baseline —— QKM 的经典参照（memory: gap4-classical-baseline）
=================================================================================
给王远峰的两层对照：
  ① 随机 null（打乱标签）→ 应 ≈ 50%：证明"确实从特征学到了信息"，不是碰运气
  ② 经典 ED 多体量走 ML   → OBC 纠缠谱/关联矩阵标量判别 PBC/TBC ↑-only Z2
     相位拓扑标签（label）。这是 QKM（pilot_gate2 那套量子 kernel）必须跨的栏。

无污染设计（关键，勿破坏）：
  - 特征 ssh_dataset_L8_labelgrid.npz ← ssh_model，OBC ED 多体量（纠缠谱/关联/bond）
  - 标签 topo_dataset_full.npz        ← build_topo_dataset，PBC/TBC Wilson loop
    γ_up snap→π 拓扑 / snap→0 平凡
  两次计算完全独立，只共享 (t1,t2,U) 坐标。标签唯一来源 = topo 的 label 字段。
  禁止用 gap4 自标自；**禁止把 zak_phase/winding_number 等单粒子不变量当特征**
  （≈ γ_up 标签信息 → 泄漏）。

标签编码：0=trivial, 1=topological, 2=critical(能隙闭合,γ 不可靠), 3=unresolved。
二分类主分析剔除 2/3 —— 91 个临界点全在 t1=t2 对角线，属相边界而非相内点。

--feat 模式：
  gap4       单特征（ε5−ε4）——LogReg 复现 69.5% 栏 + RBF-SVM（QKM 参照线）
  ent8       前 8 个纠缠谱 level——完整信息上界对照（=100%）
  classical5 5 个多体标量（gap4/ee/dimer/s_occ/lam_half）→ RBF-SVM + KTA 诊断
             ——经典栏多特征定案（memory §三栏结构：经典侧给足特征，上界参照）
  egaps      4 个物理能量缝（en1..en4 = E1−E0 … E4−E3，spectra 前 4 层能隙）
  classical9 classical5 + egaps（9 特征）——经典5 之上加"能量缝"额外部分

损失轴（每次运行都跑，2026-09-17 新增）：
  同一 X / 同一 5-fold / 同一标准化纪律下并列 RBF-SVM（hinge + max-margin）与
  KRR（平方损失，闭式解 a=(K+αI)^{-1}y 后取阈值）。**同核、同 fold、只换损失**
  → "天花板是不是 SVM-specific"的直接对照；逐特征诊断表也加一列 KRR acc。
  副产物：KRR 无 SMO / max_iter 收敛问题（本项目已记录的两个伤口：经典未调参
  伪影 88.65 vs 90.8；poly 核 γ 2-8 时核值爆到 ~6.8e4 致 libsvm 不收敛）。
  注意 KRR 会**在调坏时制造假的量子优势**（88.65 伪影的镜像）——α/γ 必须折内 CV 选。

用法：
    python baseline_ml.py --feat gap4          # 复现 69.5% 栏
    python baseline_ml.py --feat classical5    # 经典多特征栏（默认）
输出：控制台表格 + baseline_results_{feat}.npz。
"""

import argparse
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 共享 kernel/SVM 层（同目录，两个入口文件共用）
from kernel_ml_utils import (
    ALPHA_GRID, binom_ci, kta, psd_min_eig, rbf_matrix,
    run_cv_krr_rbf, run_cv_rbf, shuffle_null,
    tune_cv_krr_rbf, tune_cv_rbf,
)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
FEAT_NPZ = os.path.join(THIS_DIR, "ssh_dataset_L8_labelgrid.npz")
LABEL_NPZ = os.path.join(THIS_DIR, "topo_dataset_full.npz")
OUT_NPZ_TMPL = os.path.join(THIS_DIR, "baseline_results_{feat}.npz")

N_SPLITS = 5
N_SHUFFLE = 5          # null 打乱次数，平均更稳

# classical5 的 5 个多体标量（全部来自 OBC ED，无单粒子泄漏）
FEATURE_NAMES_5 = ["gap4", "ee", "dimer", "s_occ", "lam_half"]
FEATURE_NOTES_5 = [
    "ES gap ε5−ε4（能隙，69.5% 栏）",
    "ES von Neumann 熵 S=−Σp ln p（最强判别，triv0.45/topo1.90）",
    "bond alternation δB（dimerization / 边缘态指示）",
    "corr 矩阵自然轨道占据熵（=EE via corr matrix，U 指纹）",
    "min|λ−0.5| corr 本征值贴近 1/2（边缘模分数占据，替代恒定的密度 IPR）",
]

# 物理能量缝（spectra = 前 20 层低能物理本征值，ssh_model.get_spectrum 产物，
# npz 已带 → 能隙 = 相邻本征值差，纯代数，无需重跑 ED）
FEATURE_NAMES_EN = ["en1", "en2", "en3", "en4"]
FEATURE_NOTES_EN = [
    "能量首缝 E1−E0（记忆：全 U 鲁棒 ~95%，最强判别）",
    "能量缝 E2−E1",
    "能量缝 E3−E2",
    "能量缝 E4−E3（随 U 崩塌 93.6→53.2，U 指纹）",
]


# ── 数据加载 + 网格对齐门槛 ───────────────────────────────────────────
def load_aligned():
    feat = np.load(FEAT_NPZ)
    topo = np.load(LABEL_NPZ)
    # key 名不同（t1_arr vs t1_vals），逐轴对账——L 口径坑：
    # ssh_model 的 L 数 site（=8），build_topo 的 L 数元胞（=4 元胞=8 sites）
    assert np.allclose(feat["t1_arr"], topo["t1_vals"]), "t1 网格不对齐"
    assert np.allclose(feat["t2_arr"], topo["t2_vals"]), "t2 网格不对齐"
    assert np.allclose(feat["U_arr"], topo["U_vals"]), "U 网格不对齐"
    return feat, topo


# ── 特征构造 ──────────────────────────────────────────────────────────
def _ee_from_es(ent):
    """ES von Neumann 熵：ent_spectra 存 ε_α=−ln λ_α²，p_α=exp(−ε_α)
    （实测 20 层 Σp∈[0.9998,1.0]，截断可忽略）→ S=−Σ p ln p。"""
    p = np.exp(-ent)
    p = p / p.sum(-1, keepdims=True)
    return -(p * np.log(np.clip(p, 1e-15, None))).sum(-1)


def _corr_eigs(corr):
    """corr 矩阵 (…,8,8) 的本征值，降序。λ=自然轨道占据数。"""
    ev = np.linalg.eigvalsh(corr)            # 升序（实对称）
    return ev[..., ::-1]


def _s_occ_from_corr(corr):
    """占据熵 S_occ=−Σ[λ lnλ + (1−λ)ln(1−λ)]——单粒子密度矩阵的纠缠熵
    （王远峰"EE via corr matrix"；Slater 态=0，边缘模→分数占据→>0）。"""
    l = np.clip(_corr_eigs(corr), 1e-12, 1 - 1e-12)
    return -(l * np.log(l) + (1 - l) * np.log(1 - l)).sum(-1)


def build_features_grid(feat):
    """返回 (13,13,7,d) 特征网格 + 特征名。供 baseline 与 qkm_ml（坐标对齐）共用。"""
    ent = feat["ent_spectra"]
    corr = feat["corr_matrices"]
    gap4 = ent[..., 4] - ent[..., 3]
    ee = _ee_from_es(ent)
    dimer = feat["bond_alternation"]
    ev = _corr_eigs(corr)
    l = np.clip(ev, 1e-12, 1 - 1e-12)
    s_occ = -(l * np.log(l) + (1 - l) * np.log(1 - l)).sum(-1)
    lam_half = np.abs(ev - 0.5).min(-1)
    X_grid = np.stack([gap4, ee, dimer, s_occ, lam_half], axis=-1)
    return X_grid, list(FEATURE_NAMES_5)


def build_features_en(feat):
    """返回 (13,13,7,4) 物理能量缝网格 + 特征名。spectra 每点存前 20 层低能
    物理本征值（ssh_model.get_spectrum 产物，npz 已带），能隙 = 相邻本征值差，
    纯代数——信息早已在 npz，无需重跑 ED。
    与 build_features_grid 平行（不动共享 5 列契约），经典/量子共用。"""
    spec = feat["spectra"]
    X_en = np.stack([spec[..., 1] - spec[..., 0],
                     spec[..., 2] - spec[..., 1],
                     spec[..., 3] - spec[..., 2],
                     spec[..., 4] - spec[..., 3]], axis=-1)
    return X_en, list(FEATURE_NAMES_EN)


def build_features(feat, topo, mode):
    label = topo["label"]            # (13,13,7) int8，唯一标签来源

    if mode == "gap4":
        X_all = (feat["ent_spectra"][..., 4]
                 - feat["ent_spectra"][..., 3]).reshape(-1, 1)
    elif mode == "ent8":
        X_all = feat["ent_spectra"][..., :8].reshape(-1, 8)
    elif mode == "classical5":
        X_grid, _ = build_features_grid(feat)
        X_all = X_grid.reshape(-1, 5)
    elif mode == "egaps":
        X_en, _ = build_features_en(feat)
        X_all = X_en.reshape(-1, 4)
    elif mode == "classical9":
        X_grid, _ = build_features_grid(feat)
        X_en, _ = build_features_en(feat)
        X_all = np.concatenate([X_grid, X_en], axis=-1).reshape(-1, 9)
    elif mode == "en4":
        X_en, _ = build_features_en(feat)
        X_all = X_en.reshape(-1, 4)
    elif mode == "en234":
        X_en, _ = build_features_en(feat)
        X_all = X_en[..., 1:].reshape(-1, 3)
    else:
        raise ValueError(mode)

    # 二分类：剔除 critical(2)/unresolved(3) → 只留 triv(0)/topo(1)
    mask = ((label == 0) | (label == 1)).reshape(-1)
    X, y = X_all[mask], label.reshape(-1)[mask].astype(int)

    n_triv = int((y == 0).sum())
    n_topo = int((y == 1).sum())
    n_crit = int((label == 2).sum())
    n_unres = int((label == 3).sum())
    print(f"  点计数：triv={n_triv}  topo={n_topo}  剔除 critical={n_crit}"
          f"  unresolved={n_unres}   → 二分类 {len(y)} 点（平衡={n_triv==n_topo}）")
    return X, y


# ── 逐特征诊断表 ──────────────────────────────────────────────────────
def print_feature_diagnostics(X, y, names, gamma_best):
    """逐特征：triv/topo 均值 + KTA + 单特征判别力（SVM 与 KRR 并排）。
    两列同 fold、同全量标准化。协议差异（有意，已在表头注明）：SVM 列固定
    γ_best、C=1；KRR 列固定 γ_best、α 在 ALPHA_GRID 上 CV 选 —— KRR 没有 C 的
    等价默认值，不调 α 等于送它一个不公平的弱基线（会伪造"损失轴无关"）。"""
    print("\n  [诊断] 逐特征判别力（经典多特征栏，全量无监督标准化）")
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    print(f"  {'特征':<8}{'triv均值':>12}{'topo均值':>12}"
          f"{'KTA':>10}{'SVM acc':>11}{'KRR acc':>11}")
    for i, name in enumerate(names):
        a = Xs[:, i].reshape(-1, 1)
        acc, correct, total, _ = run_cv_rbf(a, y, gamma_best, scale=False)
        acc_k, _, _, _, _ = tune_cv_krr_rbf(a, y, gamma_grid=[gamma_best],
                                            scale=False)
        triv_m = X[:, i][y == 0].mean()
        topo_m = X[:, i][y == 1].mean()
        print(f"  {name:<8}{triv_m:>12.4f}{topo_m:>12.4f}"
              f"{kta(rbf_matrix(a, gamma=gamma_best), y):>10.4f}"
              f"{acc*100:>10.1f}%{acc_k*100:>10.1f}%")


# ── 主流程 ────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--feat", choices=["gap4", "ent8", "classical5",
                                       "egaps", "classical9", "en4","en234"],
                    default="en4")
    args = ap.parse_args()
    out_npz = OUT_NPZ_TMPL.format(feat=args.feat)

    print(f"[1] 加载 + 对齐门槛")
    feat, topo = load_aligned()
    print("  grid aligned ✓  (t1/t2/U 三轴 np.allclose 全过)")

    print(f"[2] 特征构造：mode={args.feat}")
    X, y = build_features(feat, topo, args.feat)

    print(f"[3] RBF-SVM（precomputed kernel，γ×C 在数据上 CV 选，"
          f"{N_SHUFFLE}× null）+ KRR（同核换损失，α×γ CV 选）")
    results = {}
    print("-" * 78)

    if args.feat in ("gap4", "ent8"):
        # 线性参照（旧栏复现）：LogReg（gap4 应回 69.5%）
        for name, clf in [
            ("LogReg", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
        ]:
            acc = correct = total = 0.0
            skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
            c_accs = []
            for tr, te in skf.split(X, y):
                clf.fit(X[tr], y[tr])
                p = clf.predict(X[te])
                c_accs.append(accuracy_score(y[te], p))
                correct += int((p == y[te]).sum())
                total += len(te)
            acc = float(np.mean(c_accs))
            lo, hi = binom_ci(correct, total)
            results[name] = dict(acc=acc, ci_lo=lo, ci_hi=hi,
                                 correct=int(correct), total=int(total))
            print(f"  {name:<12} acc={acc*100:6.1f}%  "
                  f"CI=[{lo*100:5.1f},{hi*100:5.1f}]")

    # RBF-SVM（主模型）
    best = tune_cv_rbf(X, y)
    acc, gamma_best, C_best, correct, total = best
    lo, hi = binom_ci(correct, total)
    run_fn = lambda y2, seed: run_cv_rbf(X, y2, gamma_best, C_best,
                                         seed=seed)[0]
    null_m, null_lo, null_hi = shuffle_null(run_fn, y, N_SHUFFLE)
    delta = acc - null_m
    verdict = ("显著 > null" if lo > null_hi else
               ("弱于/≈ null" if hi < null_lo else "不显著(CI 交叠)"))
    print(f"  RBF-SVM     acc={acc*100:6.1f}%  CI=[{lo*100:5.1f},{hi*100:5.1f}]  "
          f"(γ={gamma_best}, C={C_best})")
    print(f"  null        {null_m*100:6.1f}%±2σ=[{null_lo*100:5.1f},"
          f"{null_hi*100:5.1f}]  Δ={delta*100:+.1f}%  → {verdict}")
    results["RBF-SVM"] = dict(acc=acc, ci_lo=lo, ci_hi=hi, gamma=gamma_best,
                              C=C_best, correct=int(correct), total=int(total),
                              null=null_m, null_lo=null_lo, null_hi=null_hi)

    # ── KRR：同核、同 fold、同标准化，只换损失（hinge -> 平方，闭式解）────
    # 天花板是不是 SVM-specific 的直接对照。超参选法沿用上面同一协议
    # （全量 CV 选最优配置 -> 报该配置的 CV acc），故乐观量同阶、可比。
    b_krr = tune_cv_krr_rbf(X, y)
    acc_k, gamma_k, alpha_k, cor_k, tot_k = b_krr
    lo_k, hi_k = binom_ci(cor_k, tot_k)
    run_fn_k = lambda y2, seed: run_cv_krr_rbf(X, y2, gamma_k,
                                               alpha=alpha_k, seed=seed)[0]
    null_m_k, null_lo_k, null_hi_k = shuffle_null(run_fn_k, y, N_SHUFFLE)
    delta_k = acc_k - null_m_k
    verdict_k = ("显著 > null" if lo_k > null_hi_k else
                 ("弱于/≈ null" if hi_k < null_lo_k else "不显著(CI 交叠)"))
    print(f"  KRR         acc={acc_k*100:6.1f}%  "
          f"CI=[{lo_k*100:5.1f},{hi_k*100:5.1f}]  (γ={gamma_k}, α={alpha_k})")
    print(f"  null(KRR)   {null_m_k*100:6.1f}%±2σ=[{null_lo_k*100:5.1f},"
          f"{null_hi_k*100:5.1f}]  Δ={delta_k*100:+.1f}%  → {verdict_k}")
    # 损失轴判定：用 CI 交叠说话，不凭"看着高"下结论
    ci_overlap = (lo_k <= hi) and (lo <= hi_k)
    print(f"  [损失轴] KRR − RBF-SVM = {(acc_k-acc)*100:+.1f}%   CI "
          + ("交叠 -> 无显著差异（损失轴没改变天花板）" if ci_overlap else
             "不交叠 -> 有显著差异，先复核两侧调参再解释"))
    results["KRR"] = dict(acc=acc_k, ci_lo=lo_k, ci_hi=hi_k, gamma=gamma_k,
                          alpha=alpha_k, correct=int(cor_k), total=int(tot_k),
                          null=null_m_k, null_lo=null_lo_k, null_hi=null_hi_k)

    if args.feat in ("classical5", "egaps", "classical9", "en4"):
        names = (FEATURE_NAMES_5 if args.feat == "classical5" else
                 FEATURE_NAMES_EN if args.feat == "egaps" else
                 FEATURE_NAMES_EN if args.feat == "en4" else
                 FEATURE_NAMES_EN[1:] if args.feat == "en234" else
                 FEATURE_NAMES_5 + FEATURE_NAMES_EN)
        print_feature_diagnostics(X, y, names, gamma_best)
        # PSD 检查（RBF kernel 结构保证 PSD，数值仍要查）
        sc = StandardScaler().fit(X)
        Kc = rbf_matrix(sc.transform(X), gamma=gamma_best)
        print(f"  [诊断] 整体{len(names)}特征 KTA = {kta(Kc, y):+.4f}")

        print(f"\n  [诊断] K_C PSD min_eig = {psd_min_eig(Kc):+.3e}"
              f"（应 ≥ −1e-9）")
        print("  [框架警示] 经典多特征=完整信息上界参照（ent8 先例 100%），"
              "不是 QKM 要跨的栏；栏仍是 gap4=69.5%")

    print("-" * 78)
    np.savez(out_npz, feature_mode=args.feat,
             n_triv=int((y == 0).sum()), n_topo=int((y == 1).sum()),
             results=results)
    print(f"结果已存 {out_npz}")


if __name__ == "__main__":
    main()
