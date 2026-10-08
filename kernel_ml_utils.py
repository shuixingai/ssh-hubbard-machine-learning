#!/usr/bin/env python3
"""
kernel_ml_utils.py — 混合 kernel SVM 共享层（baseline_ml.py 与 qkm_ml.py 共用）
================================================================================
两类特征 → 两个 n×n PSD kernel → 加权融合（memory: gap4-classical-baseline
§"kernel 融合设计"）。把"理论标量特征做成 kernel 矩阵"的关键注意点都在这里。

核心原则 = 不要在特征空间合并，把两边都变成 kernel 再相加：
    K_hyb(w) = w·K̂_Q + (1−w)·K̂_C ,    K̂ = K / ‖K‖_F   (Frobenius 归一化)

★ 归一化用「正标量缩放」→ 不改变 PSD，SVM dual 恒可解。
★ 不要先双中心化再求和：中心化会去掉沿全 1 方向的贡献，可能造出负特征值，
  K_hyb 不再是合法 kernel，SVC 会不收敛。双中心化只用于 KTA 诊断
  （centered KTA = translation-invariant alignment，见 kta()）。

验证协议（怎么确认这些技巧合适）：
    1. PSD 数值检查    psd_min_eig() ≥ −1e-9
    2. KTA             对 K_Q / K_C 各分量单独算 → 低对齐=互补（混合有空间）、
                       高对齐=冗余（消融会暴露）
    3. 消融三栏        量子-only / 经典-only / 混合——混合须赢过更好单侧，
                       配 binomial CI（binom_ci）
    4. CV 纪律         缩放与超参只在训练折内（run_cv_rbf 内置 StandardScaler
                       训练折拟合）；混合栏全量无监督缩放 + 超参 CV 选，两栏同协议
    5. 决策图          SVM 决策画回 (t1,t2) 平面逐 U 层，边界应贴 t1=t2 线
    6. 损失轴消融      同一 K / 同一 fold / 同一标准化纪律下**只换损失函数**：
                       SVM(hinge + max-margin) vs KRR(平方损失，闭式解)。
                       ——"天花板是不是 SVM-specific"的直接对照（见文件末 KRR 段）

★ 损失轴为什么值得单列：项目已封掉「核家族」(RBF / poly2 / poly3 / 量子 ZZ 全饱和
  ~91.9%) 与「量子实现」(PennyLane GNN / Qiskit ZZ 均未翻过)，但**损失一直是 hinge**。
  KRR 用同一个 K、同一个 fold、同一个 scaler，只把 hinge 换成平方损失 → 若仍 91.9%，
  负结果从「核家族无关」升级到「模型家族无关」；若显著更高，说明 margin 机制在丢信息。
  副产物：KRR 是闭式线性解，没有 SMO / max_iter 收敛问题（本项目两个已记录的伤口：
  经典未调参伪影 88.65 vs 90.8、poly 核 gamma 2-8 时核值爆到 ~6.8e4 致 libsvm 不收敛）。
"""

import numpy as np
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# ── kernel 构造 ───────────────────────────────────────────────────────
def rbf_matrix(X, Y=None, gamma=1.0):
    """RBF kernel：exp(−γ‖x−x'‖²)。Y=None 时做两两（X 自身），否则 X×Y。
    经典标量特征 xᵢ → K_C(i,j) = rbf_matrix(x, gamma)[i,j] 即得 PSD 矩阵。"""
    X = np.asarray(X, dtype=float)
    if Y is None:
        G = X @ X.T
        d = np.einsum("ii->i", G)
        D = d[:, None] + d[None, :] - 2 * G
    else:
        Y = np.asarray(Y, dtype=float)
        D = np.einsum("ii->i", X @ X.T)[:, None] \
            + np.einsum("ii->i", Y @ Y.T)[None, :] - 2 * (X @ Y.T)
    return np.exp(-gamma * np.maximum(D, 0.0))


def frob_normalize(K):
    """正标量缩放：K/‖K‖_F。保 PSD（缩放不改变符号），只对齐量级——
    MKL 加和前必做，否则量级大的 kernel 平凡主导。"""
    K = np.asarray(K, dtype=float)
    n = np.linalg.norm(K, "fro")
    return K / n if n > 0 else K


def center_kernel(K):
    """双中心化（仅诊断用，勿用于加和）。"""
    K = np.asarray(K, dtype=float)
    n = K.shape[0]
    J = np.ones((n, n)) / n
    return K - J @ K - K @ J + J @ K @ J


def hybrid_kernel(K_q, K_c, w):
    """K_hyb = w·K̂_Q + (1−w)·K̂_C（各自先 Frobenius 归一化）。"""
    return w * frob_normalize(K_q) + (1.0 - w) * frob_normalize(K_c)


# ── 诊断 ──────────────────────────────────────────────────────────────
def psd_min_eig(K):
    """PSD 数值检查：最小特征值（应 ≥ −1e-9）。"""
    K = (np.asarray(K, dtype=float) + np.asarray(K, dtype=float).T) / 2
    return float(np.linalg.eigvalsh(K).min())


def kta(K, y):
    """kernel-target alignment：A = ⟨K_c, yyᵀ⟩_F / (‖K_c‖_F·‖yyᵀ‖_F)。
    用双中心化 kernel → translation-invariant。SVM 跑之前就知道哪个源
    真带相变信息；低对齐 = 互补（混合有空间）、高对齐 = 冗余。"""
    y = np.asarray(y, dtype=float)
    Kc = center_kernel(np.asarray(K, dtype=float))
    yc = y - y.mean()
    yy = np.outer(yc, yc)
    num = float(np.sum(Kc * yy))
    den = np.linalg.norm(Kc, "fro") * np.linalg.norm(yy, "fro")
    return num / den if den > 0 else 0.0


def binom_ci(correct, total, level=0.95):
    """Wilson 区间（小样本 <100 测试点必须用）。"""
    lo, hi = binomtest(int(correct), int(total)).proportion_ci(
        confidence_level=level, method="wilson")
    return float(lo), float(hi)


# ── CV（precomputed kernel 版）────────────────────────────────────────
def _guard_splits(n_splits, y):
    k = int(min(np.bincount(y)))
    if k < 2:
        raise ValueError(f"每类样本不足（min={k}），无法分层 CV")
    return min(n_splits, k)


def run_cv_precomputed(K, y, C=1.0, n_splits=5, seed=42):
    """分层 5-fold on precomputed kernel。训练折用 K[tr][:, tr]，
    测试折用 K[te][:, tr]（行=测试、列=训练过的支持向量）。返回
    (mean_acc, correct, total, accs)。"""
    K = np.asarray(K, dtype=float)
    n_splits = _guard_splits(n_splits, y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs, correct, total = [], 0, 0
    for tr, te in skf.split(K, y):
        clf = SVC(kernel="precomputed", C=C)
        clf.fit(K[np.ix_(tr, tr)], y[tr])
        pred = clf.predict(K[np.ix_(te, tr)])
        accs.append(accuracy_score(y[te], pred))
        correct += int((pred == y[te]).sum())
        total += len(te)
    return float(np.mean(accs)), correct, total, accs


def run_cv_rbf(X, y, gamma=1.0, C=1.0, n_splits=5, seed=42, scale=True):
    """分层 5-fold RBF-SVM。StandardScaler 只在训练折内拟合（CV 纪律）：
    训练折先 fit+transform 再建 K_tr；测试折用训练折的 scaler 变换后建
    K_te×tr。返回 (mean_acc, correct, total, accs)。"""
    X = np.asarray(X, dtype=float)
    n_splits = _guard_splits(n_splits, y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs, correct, total = [], 0, 0
    for tr, te in skf.split(X, y):
        if scale:
            sc = StandardScaler().fit(X[tr])
            Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        else:
            Xtr, Xte = X[tr], X[te]
        clf = SVC(kernel="precomputed", C=C)
        clf.fit(rbf_matrix(Xtr, gamma=gamma), y[tr])
        pred = clf.predict(rbf_matrix(Xte, Xtr, gamma=gamma))
        accs.append(accuracy_score(y[te], pred))
        correct += int((pred == y[te]).sum())
        total += len(te)
    return float(np.mean(accs)), correct, total, accs


# ── 超参选择（在数据上 CV 选，两栏同协议可比）────────────────────────
GAMMA_GRID = [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
C_GRID = [0.1, 1.0, 10.0]
W_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]   # w=0 → 纯经典 kernel，w=1 → 纯量子 kernel
ALPHA_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]   # KRR 岭强度（≈1/C 方向）


def tune_cv_precomputed(K, y, C_grid=C_GRID, seed=42):
    """在 C 网格上 CV 选最好的，返回 (best_acc, C, correct, total)。"""
    best = None
    for C in C_grid:
        acc, correct, total, _ = run_cv_precomputed(K, y, C=C, seed=seed)
        if best is None or acc > best[0]:
            best = (acc, C, correct, total)
    return best


def tune_cv_rbf(X, y, gamma_grid=GAMMA_GRID, C_grid=C_GRID, seed=42):
    """在 γ×C 网格上 CV 选最好的，返回 (best_acc, gamma, C, correct, total)。"""
    best = None
    for g in gamma_grid:
        for C in C_grid:
            acc, correct, total, _ = run_cv_rbf(X, y, g, C=C, seed=seed)
            if best is None or acc > best[0]:
                best = (acc, g, C, correct, total)
    return best


# ── 核岭回归（KRR）：同核、同 fold、只换损失 ──────────────────────────
# 与 SVM 共用同一个 K，区别只在损失：hinge(+max-margin, 迭代解) -> 平方(+L2, 闭式解)
#     a = (K + alpha·I)^{-1} (y − ȳ)        f(x) = K_x @ a + ȳ
# 分类用法 = 对连续回归输出取阈值。文献口径：ridge / logistic / SVM 是"同一个模型、
# 同一个惩罚、三种损失"；只有 hinge 在分对且越界的点上恒为 0（→ 稀疏，才有支持向量），
# KRR 全点非零，但两者决策边界在同一核同一惩罚下高度重合。
#
# 诚实前提（勿删）：
#   - KRR 是回归器，标签须是数值 → 本层内部把 {0,1} 映射成 {-1,+1}，返回值仍是类别。
#   - np.sign(0)=0 不是类别 → 判定用 f>0 → 1(topo)，否则 0(trivial)（见 _krr_pred_to_label）。
#   - sklearn KernelRidge **无截距**；本层显式去均值补上（center=True）。本数据标签
#     精确平衡(546/546)时影响≈0，但非平衡数据必需——不留隐藏前提。
#   - 超参选法沿用本项目既有协议（全量 CV 选 → 报该配置的 CV acc），与 tune_cv_rbf
#     同协议，故 KRR vs SVM 的乐观量同阶、直接可比。
#   - 反向风险：KRR 调坏了会**制造假的量子优势**（88.65 伪影的镜像）。alpha 与 gamma
#     必须折内 CV 选，不许拍默认值。


def _krr_labels(y):
    """{0,1} → {-1,+1}（KRR 是回归器，需要数值标签）。传 ±1 也幂等。"""
    y = np.asarray(y)
    if y.min() < 0:
        return y.astype(float)
    return np.where(y > 0, 1.0, -1.0)


def _krr_pred_to_label(pred):
    """连续回归输出 → 类别：f>0 → 1(topo)，否则 0(trivial)。
    不用 np.sign：sign(0)=0 不是类别，会静默造出第三类。"""
    return (np.asarray(pred, dtype=float) > 0.0).astype(int)


def krr_fit_predict(K_tr, y_tr, K_te, alpha=1.0, center=True):
    """闭式核岭回归：解 (K_tr + alpha·I) a = (y_tr − ȳ)，返回 K_te @ a (+ ȳ)。
    K_tr 必须 PSD（+alpha·I 后正定）。数值奇异时回退 lstsq —— 不静默出 NaN。
    center=True 补上 sklearn KernelRidge 缺的截距（见段首前提）。"""
    K_tr = np.asarray(K_tr, dtype=float)
    y = _krr_labels(y_tr)
    Ks = (K_tr + K_tr.T) / 2.0                     # 对称化（量子核可能不对称）
    ybar = float(y.mean()) if center else 0.0
    A = Ks + float(alpha) * np.eye(Ks.shape[0])
    try:
        a = np.linalg.solve(A, y - ybar)
    except np.linalg.LinAlgError:
        a, *_ = np.linalg.lstsq(A, y - ybar, rcond=None)   # 兜底
    return np.asarray(K_te, dtype=float) @ a + ybar


def run_cv_krr_precomputed(K, y, alpha=1.0, n_splits=5, seed=42):
    """分层 5-fold KRR on precomputed kernel —— run_cv_precomputed 的损失替换版。
    同一个 K、同一 fold 切法、同一返回契约 (mean_acc, correct, total, accs)。"""
    K = np.asarray(K, dtype=float)
    y = np.asarray(y, dtype=int).copy()
    if y.min() < 0:
        y = (y > 0).astype(int)                    # {-1,+1} → {0,1}
    n_splits = _guard_splits(n_splits, y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs, correct, total = [], 0, 0
    for tr, te in skf.split(K, y):
        pred = _krr_pred_to_label(
            krr_fit_predict(K[np.ix_(tr, tr)], y[tr],
                            K[np.ix_(te, tr)], alpha=alpha))
        accs.append(accuracy_score(y[te], pred))
        correct += int((pred == y[te]).sum())
        total += len(te)
    return float(np.mean(accs)), correct, total, accs


def run_cv_krr_rbf(X, y, gamma=1.0, alpha=1.0, n_splits=5, seed=42, scale=True):
    """分层 5-fold KRR（RBF 核）—— run_cv_rbf 的损失替换版。
    StandardScaler 只在训练折内 fit（同 CV 纪律）；测试折用训练折 scaler 变换后
    建 K_te×tr。返回 (mean_acc, correct, total, accs)。"""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int).copy()
    if y.min() < 0:
        y = (y > 0).astype(int)
    n_splits = _guard_splits(n_splits, y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs, correct, total = [], 0, 0
    for tr, te in skf.split(X, y):
        if scale:
            sc = StandardScaler().fit(X[tr])
            Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        else:
            Xtr, Xte = X[tr], X[te]
        pred = _krr_pred_to_label(
            krr_fit_predict(rbf_matrix(Xtr, gamma=gamma), y[tr],
                            rbf_matrix(Xte, Xtr, gamma=gamma), alpha=alpha))
        accs.append(accuracy_score(y[te], pred))
        correct += int((pred == y[te]).sum())
        total += len(te)
    return float(np.mean(accs)), correct, total, accs


def tune_cv_krr_precomputed(K, y, alpha_grid=ALPHA_GRID, seed=42):
    """在 alpha 网格上 CV 选最好的，返回 (best_acc, alpha, correct, total)。"""
    best = None
    for a in alpha_grid:
        acc, correct, total, _ = run_cv_krr_precomputed(K, y, alpha=a, seed=seed)
        if best is None or acc > best[0]:
            best = (acc, a, correct, total)
    return best


def tune_cv_krr_rbf(X, y, gamma_grid=GAMMA_GRID, alpha_grid=ALPHA_GRID,
                    seed=42, scale=True, n_splits=5):
    """在 gamma×alpha 网格上 CV 选最好的，返回
    (best_acc, gamma, alpha, correct, total)。
    网格 9γ×7α=63 组 × 5 fold（tune_cv_rbf 是 27 组）→ 1092 点量级约 1-2 min。
    scale=False 用于调用方已在折外做过全量标准化（如逐特征诊断表）。"""
    best = None
    for g in gamma_grid:
        for a in alpha_grid:
            acc, correct, total, _ = run_cv_krr_rbf(X, y, g, alpha=a,
                                                    n_splits=n_splits,
                                                    seed=seed, scale=scale)
            if best is None or acc > best[0]:
                best = (acc, g, a, correct, total)
    return best


def shuffle_null(run_fn, y, n_shuffle=5, seed=0):
    """null：打乱标签 n_shuffle 次，各跑一次 run_fn(y_shuf, seed=s)。
    run_fn 是绑好数据/X 的闭包，签名 run_fn(y2, seed) → mean_acc。
    返回 (null_mean, null_lo, null_hi) = mean ± 2σ。"""
    rng = np.random.default_rng(seed)
    accs = []
    for s in range(n_shuffle):
        y_shuf = y.copy()
        rng.shuffle(y_shuf)
        accs.append(run_fn(y_shuf, seed=s))
    m, sd = float(np.mean(accs)), float(np.std(accs))
    return m, m - 2 * sd, m + 2 * sd


if __name__ == "__main__":
    # 自检：RBF / |G|² 都应 PSD；加和（Frobenius 归一化后）也应 PSD
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 5))
    Kc = rbf_matrix(X, gamma=0.5)
    G = rng.normal(size=(40, 8)) + 1j * rng.normal(size=(40, 8))
    Kq = np.abs(G @ G.conj().T) ** 2
    Kh = hybrid_kernel(Kq, Kc, 0.5)
    print(f"min_eig K_C  = {psd_min_eig(Kc):+.3e}")
    print(f"min_eig K_Q  = {psd_min_eig(Kq):+.3e}")
    print(f"min_eig K_hyb= {psd_min_eig(Kh):+.3e}  (均应 ≥ −1e-9)")

    # ── KRR 自检 1：闭式解必须与 sklearn KernelRidge 逐元素吻合 ─────────
    # center=False 口径 = 纯闭式 (K+αI)^{-1}y，与 sklearn 定义一致；差 > 1e-9
    # 说明本层实现（对称化 / 标签映射）有 bug，先修再往下。
    from sklearn.kernel_ridge import KernelRidge
    Xtr, Xte = rng.normal(size=(30, 4)), rng.normal(size=(10, 4))
    Ktr, Kte = rbf_matrix(Xtr, gamma=0.7), rbf_matrix(Xte, Xtr, gamma=0.7)
    ypm = np.where(rng.random(30) > 0.5, 1.0, -1.0)      # ±1 回归标签
    mine = krr_fit_predict(Ktr, ypm, Kte, alpha=0.3, center=False)
    ref = KernelRidge(kernel="precomputed", alpha=0.3).fit(Ktr, ypm).predict(Kte)
    err = float(np.abs(mine - ref).max())
    print(f"KRR vs sklearn KernelRidge  max|Δ|={err:.2e}  "
          f"{'PASS' if err < 1e-9 else 'FAIL'}  (center=False 口径)")

    # ── KRR 自检 2：可分 2 簇上 KRR 与 SVM 应都 ≈100%，且返回契约一致 ──
    Xs = np.vstack([rng.normal(size=(40, 5)) - 3.0,
                    rng.normal(size=(40, 5)) + 3.0])
    ys = np.array([0] * 40 + [1] * 40)
    acc_k, c_k, t_k, _ = run_cv_krr_rbf(Xs, ys, gamma=0.1, alpha=0.1)
    acc_s, _, _, _ = run_cv_rbf(Xs, ys, gamma=0.1, C=1.0)
    print(f"可分 2 簇  KRR acc={acc_k*100:5.1f}% (correct={c_k}/{t_k})  "
          f"SVM acc={acc_s*100:5.1f}%  均应 ≈100%")
