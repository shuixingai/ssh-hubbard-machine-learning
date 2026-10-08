#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tier1_mobility_edge_inference.py —— **Tier-1 MVP**：能否从有限 OBC 可观测反演体态迁移率边？
==============================================================================================

一句话
------
**标签 `ε_c` 来自无穷 N 的转移矩阵；特征来自有限 OBC 系统的基态。问：前者能不能被后者学出来？**

为什么这件事有科学内容（而不是"又一个 ML 拟合"）
----------------------------------------------
* 老路子（v22 之前）的标签是 `sign(t₂−t₁)` 这类**单粒子拓扑不变量**：它是**单变量的阈值函数**
  ⇒ 一个特征就能拿 100% ⇒ 100% 不是贡献（硬约束 3）。
* `ε_c(λ,α)` 是**热力学极限量**，且实测**依赖 α 的数论性质**（C2/C3）。
  ⇒ 没有任何单一有限尺寸可观测能**直接读出**它；能否学到是一个**真问题**。
* 两种可能的结局**都有价值**：
  - 学得到 ⇒ 建立了"从有限观测反演体态迁移率边"的通道（`U≠0`/DMRG 才有意义）；
  - 学不到 ⇒ 说明有限尺寸可观测**原则上**不含该信息 ⇒ **Tier-2 不值得做**（最省的判死路径）。

标签（唯一来源：转移矩阵 / `aa_ssh_lyap_engine.py`）
--------------------------------------------------
* `eps_hi` = 稳健扩展区**上界**（= 迁移率边位置）
* `m_ext`  = 二分类「是否存在扩展态」（辅助，判别用**平衡准确率**，主指标禁止用 acc）

特征（唯一来源：有限 OBC 基态 / `aa_ssh_obc_features.py`）
--------------------------------------------------------
* **primary**（F1–F3：`spec` + `ent` + `dens`）——合法的有限尺寸可观测
* **oracle**（F4：`ipr`）——有限尺寸局域化度量，与标签同源，**必须单独报**

切分（预注册）
------------
| 切分 | 训练 | 测试 | 考什么 |
|---|---|---|---|
| **S1** | 70% 的 `(λ,α,φ)` 参数点（**按参数点分组**，防同点不同 L 泄漏） | 其余 30% | 上界/自检 |
| **S2** | `L ∈ {16,24}` | `L ∈ {32,48}` | ★ **热力学极限外推**（最关键） |
| **S4** | `α ∈ {golden, 0.37, 1/π}` | `α ∈ {√2−1, 0.7549}` | ★ **跨无理数**（数论泛化） |
| **S5** | `φ ∈ {0, π/2}` | `φ ∈ {π/4, 3π/4}` | 对**纯噪声参数**的稳健性（标签与 φ 无关） |

基线（预注册）
------------
| 名 | 内容 | 作用 |
|---|---|---|
| **B1** | **只用参数 `(v,w,λ)` 的闭式/平滑拟合**（Ridge + 候选闭式仿射重标定） | ★ **解析竞争者**：B1 已经满分 ⇒ ε_c 实际闭式 ⇒ 主线死 |
| **B2** | **最好的单个特征**（逐特征 Ridge） | ★ 老毛病检测：单特征满分 ⇒ 不是多特征问题 |
| **B3** | 阴性/上限对照：用同一特征预测**拓扑标签** `1[GM_finite(w_n) > v]` | 证明"特征里确实有单粒子信息"，失败不是特征坏了 |
| **B4** | 标签打乱（5 次） | 噪声下限，应 ≤ 0 |

预注册判决（见 §E，脚本自动打印）
--------------------------------
★ **判据结构的关键**：ML **看不到**参数 `λ`（它只拿到有限 OBC 可观测），而 B1 **直接拿到**
`λ, v, w`。所以 `ΔR² = R²_ML − R²_B1` 是「**无参数反演** vs **有参数拟合**」之差，
回答的是「需不需要 ML」，**不是**「可观测量里有没有信息」。两个问题必须分开报。

* **V0 自检**：S1 的 ML 测试 `R² ≥ 0.90`，否则流水线本身就坏了（先修，不下任何结论）
* **V1 代理模型(α)判死**：**B1（有 λ）在 S2 上 `R² ≥ 0.95`** ⇒ `ε_c` 是 `(v,w,λ)` 的光滑函数
  ⇒ 「拿 ML 当 `ε_c` 的代理模型」无价值。**这一条不杀观测反演框架 (β)**。
* **V2 观测反演(β)存活**：S2 **且** S4 的 `R²_ML ≥ 0.85` 且配对 bootstrap 95% CI 下界 `> 0.50`
  （即：**只凭有限观测量、且不知道 λ**，也能跨 L、跨 α 反演迁移率边）
* **V2b 对比**：`ΔR²`（>0 ⇒ 观测侧比"已知 λ"信息更多；≈0 ⇒ 等效；<0 ⇒ 观测侧有损）
* **V3 平凡**：B2（单特征）在 S2 上 `R² ≥ 0.95` ⇒ 老毛病 ⇒ 降级
* **V4 无效**：B4 平均 `R² > 0.05` ⇒ 特征里没有信息
* **V5 判死路径**：S2 的 `R²_ML < 0.50` ⇒ **Tier-2 不值得做**

⚠️ 已知弱点（**必须写进任何对外汇报**）
-----------------------------------
`U = 0` 时标签与特征来自**同一个单粒子哈密顿量**（只是"无穷 N 解析侧" vs "有限 OBC 观测侧"）。
"三源独立"（硬约束 1）在 Tier-1 只做到**部分**隔离。真正的独立要靠 **Tier-2 的 `U≠0` + DMRG**。

★ v27 鲁棒性修改（2026-10-09，**读完上面再读这一段**）
----------------------------------------------------
同一条命令在两个 Python 环境（numpy 2.5.1 vs 1.26.4）曾给出不同的 R²
（S2：`0.7158` vs `0.7479`）。**根因不是代码逻辑**（完整 `1040×98` 特征矩阵跨 3 个独立进程
哈希**逐位相同**、`PYTHONHASHSEED` 固定与否**无影响**、独立重建 S1 流水线**精确复现**），
而是两处**脆弱的数据依赖**。下面三条已修：

1. **KRR 的 RBF 尺度改成预注册固定网格**。原为 `g0 = 1/median(成对平方距离)`——一个数据导出量，
   而 hp 网格写作 `gm·g0` ⇒ numpy/BLAS 一变、`g0` 第 4 位有效数字一变，`argmin` 选中的 hp 就翻。
   现用 `KRR_G_GRID × KRR_A_GRID`，**与数据无关**；数据导出的 `g0` 只打印出来作诊断。
2. **报 R² 在整张 hp 网格上的谱**（min / 中位 / max + 摆幅）。**选择仍然只用折内 CV**，
   但"换个 hp 会差多少"必须可见——只报被选中那一个数会给人虚假的精确感。
   ★ **并且把"谱中位数"当作鲁棒口径报出来**：实测**被 `argmin` 选中的那个 R² 跨环境差 0.03**
   （甚至把 V2 在 ❌/✅ 之间翻），而**谱中位数只差 0.006–0.011** —— 因为中位数是
   **"成员固定"**的统计量（永远是整张预注册网格）。
   ⚠️ 试过并**否决**"取折内 CV 前 5 名做袋装平均"：前 5 名的**成员本身随环境变**，
   跨环境差 0.075，比只取 argmin 还糟。**只有成员固定的统计量才稳。**
3. **`keep` 判据从绝对阈值 `sd > 1e-10` 改成相对自身量级**。原写法**恰好有特征踩在阈值上**，
   一次翻转让 `g0` 跳 2.8%。新判据见 `_prep_train` 的 docstring。

⇒ **引用本脚本的 R² 时，必须连同 python 路径与 numpy 版本一起记录**（主文档 §8.5 #30）。

⚠️ **`--quick` 是冒烟自检、不是判决模式**：网格被砍到极小，那些 ❌ **不构成任何科学结论**
（v26 曾把一次 `--quick` 的输出当生产判决，见主文档 §8.5 #25）。

用法
----
    python tier1_mobility_edge_inference.py --quick          # 自检（约 1 min）
    python tier1_mobility_edge_inference.py                  # 完整（约 5-8 min）
    python tier1_mobility_edge_inference.py --reuse-labels   # 复用标签缓存
    python tier1_mobility_edge_inference.py --nE 241 --N2 192000   # 提高分辨率
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from aa_ssh_lyap_engine import (                     # noqa: E402
    ALPHA_G, SQRT2_M1, DEFAULT_MIN_RUN, label_point, w_seq,
)
from aa_ssh_obc_features import features             # noqa: E402

LOG = []
OUT_NPZ = os.path.join(HERE, "tier1_results.npz")
OUT_LOG = os.path.join(HERE, "tier1_mobility_edge_inference_log.txt")


def _grid_sig(lams, alphas, phis):
    """标签网格的短指纹。★ v27：**缓存文件名必须带它**。

    踩过的第二个坑：`--quick` 只改**标签网格**（λ / α / φ 的个数），**不改**
    `nE/N1/N2/min_run` ⇒ 在旧命名下它会用**同一个文件名**保存一份小网格缓存，
    把 17 分钟的生产缓存**覆盖掉**。（读取侧有 `keys` 全等校验、不会静默复用错数据，
    但**覆盖是不可逆的**。）
    """
    s = repr(([float(x) for x in lams], [float(x) for x in alphas], [float(x) for x in phis]))
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:8]


def label_cache_path(nE, N1, N2, min_run, grid_sig):
    """★ 标签缓存**按配置 + 网格命名**（见 `_grid_sig`）。

    踩过的坑：用固定文件名 `tier1_labels.npz` 时，一次 `--quick` 冒烟跑会把
    生产配置的缓存**静默覆盖**，随后 `--reuse-labels` 因为配置不匹配而**重新算 17 分钟**
    （而且看起来像"缓存没生效"）。
    """
    return os.path.join(HERE, f"tier1_labels_nE{nE}_N1{N1}_N2{N2}_mr{min_run}_{grid_sig}.npz")



def say(s=""):
    print(s, flush=True)
    LOG.append(s)


# ══════════════════════════════════════════════════════ 小工具：ML 内核
# 全部闭式实现（只依赖 numpy）⇒ 复现无版本坑。

def _center(Xtr, Xte):
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd < 1e-12] = 1.0
    return (Xtr - mu) / sd, (Xte - mu) / sd


def _median_pos_sqdist(X):
    """标准化后成对平方距离的中位数（>0），用作 RBF 尺度；空则退化为 1。"""
    D = _sqdist(X, X)
    pos = D[D > 0]
    if pos.size == 0:
        return 1.0
    return float(np.median(pos))


def _ridge_fit(X, y, alpha):
    """闭式 ridge（特征已标准化，含不惩罚的截距）。"""
    n, d = X.shape
    Xa = np.hstack([X, np.ones((n, 1))])
    A = Xa.T @ Xa + alpha * np.eye(d + 1)
    A[-1, -1] -= alpha                      # 不惩罚截距
    w = np.linalg.solve(A, Xa.T @ y)
    return w


def _ridge_pred(w, X):
    return X @ w[:-1] + w[-1]


def _sqdist(A, B):
    a2 = (A * A).sum(1)[:, None]
    b2 = (B * B).sum(1)[None, :]
    D = a2 + b2 - 2.0 * A @ B.T
    return np.maximum(D, 0.0)


def _r2(y, yh):
    ss = np.sum((y - y.mean()) ** 2)
    if ss <= 0:
        return float("nan")
    return float(1.0 - np.sum((y - yh) ** 2) / ss)


def _mae(y, yh):
    return float(np.mean(np.abs(y - yh)))


def _acc(y, yh):
    return float(np.mean((yh > 0.5) == (y > 0.5)))


def _kfold_by_group(groups, n, k=5, seed=0):
    """按 group 分折（同 group 不跨折）——防同参数点不同 L 的泄漏。"""
    rng = np.random.default_rng(seed)
    if groups is None:
        idx = rng.permutation(n)
        return [idx[i::k] for i in range(k)]
    g = np.asarray(groups)
    ug = np.unique(g)
    rng.shuffle(ug)
    assign = {gg: i % k for i, gg in enumerate(ug)}
    fold = np.array([assign[gg] for gg in g])
    return [np.where(fold == i)[0] for i in range(k)]


def _fit_one(kind, Xtr, ytr, hp):
    """在（已标准化的）训练集上拟合一个具体超参，返回预测函数。"""
    ymean = float(ytr.mean())
    yc = ytr - ymean
    if kind == "ridge":
        w = _ridge_fit(Xtr, yc, hp[0])
        return lambda X: _ridge_pred(w, X) + ymean
    g, lam = hp
    K = np.exp(-g * _sqdist(Xtr, Xtr))
    a = np.linalg.solve(K + lam * np.eye(K.shape[0]), yc)
    return lambda X: (np.exp(-g * _sqdist(X, Xtr)) @ a) + ymean


def _prep_train(Xtr, clip=8.0):
    """训练侧标准化元数据。**丢弃在训练集上"数值上等于常数"的特征**。

    ★ 为什么要丢：若某特征在训练尺寸上方差 ~0（例如某个 Peschel 本征值在 L=16,24
      上都被数值截断到 ~1e-16），它在训练集上"没有信息"；但在测试尺寸（L=48）上
      可能取到完全不同的值 ⇒ 标准化后成为 `1e3` 量级的**外点**，一个特征就能把
      线性模型彻底炸掉（实测跨 L 的 `ridge R² = −1e15`）。这类特征**本来就没有可迁移
      信息**，丢掉是正确处置，不是掩盖失败。

    ★ v27 鲁棒性修改 3：判据从**绝对**阈值 `sd > 1e-10` 改为**相对自身量级**。
      原写法对量纲不同的特征不公平，而且**恰好有特征踩在 `1e-10` 上** ⇒ numpy/BLAS
      版本一变 `keep` 就翻，`g0`、被选中的 hp、最终 R² 跟着跳（实测 `g0` 跳 2.8%）。
      新判据要求两条同时成立：
        (i) `sd > 1e-8 · max(|mu|, sd)` —— 相对特征**自身量级**（1e-8 ≈ 1e8·机器 eps，
            数值上等同于"常数"）；
        (ii) `sd > 1e-12 · max_j sd_j` —— 相对**全体特征的最大 sd**，作为绝对下限，
            防止量级极小的退化特征被标准化放大成噪声。
    """
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    scale = np.maximum(np.abs(mu), sd)
    keep = (sd > 1e-8 * scale) & (sd > 1e-12 * max(float(sd.max()), 1e-300))
    if not np.any(keep):                      # 极端兜底：全常数
        keep = np.ones(Xtr.shape[1], dtype=bool)
    return mu, sd, keep


def _apply_prep(X, mu, sd, keep, clip=8.0):
    """标准化 + **限幅**（返回标准化矩阵与被限幅的元素个数）。"""
    Z = (X[:, keep] - mu[keep]) / np.where(sd[keep] < 1e-12, 1.0, sd[keep])
    nclip = int(np.sum(np.abs(Z) > clip))
    return np.clip(Z, -clip, clip), nclip


# ★ v27 鲁棒性修改 1：KRR 的 RBF 尺度**不再由数据决定**。
#   原实现 `g0 = 1/median(成对平方距离)` 是一个**数据导出量**：它在第 4 位有效数字上
#   随 numpy/BLAS 版本变化，而 hp 网格写成 `gm·g0` ⇒ `argmin` 选中的 hp 会翻
#   ⇒ 最终 R² 在不同环境间差 ±0.03（实测 S2：`0.7158` vs `0.7479`）。
#   现改成**预注册的固定网格**：特征已逐列标准化（单位方差），`keep` 后维度 d≈74
#   ⇒ 尺度本来就在 `1/d ≈ 1.4e-2` 量级；下面这张网格向两侧各覆盖约两个量级，与数据无关。
#   ⚠️ 数据导出的 `g0` 仍然算出来、但**只作诊断打印**（用来确认固定网格把它包住了），
#      不参与任何选择。
KRR_G_GRID = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
KRR_A_GRID = (1e-4, 1e-2, 1e-1, 1.0)


def _hp_grid(kind, g0=None):
    """超参候选。**ridge** 用 8 档正则；**krr** 用预注册固定网格（见上面的注释）。

    `g0` 参数保留只为向后兼容，**不再被使用**。
    """
    if kind == "ridge":
        return [(a,) for a in (1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)]
    return [(g, a) for g in KRR_G_GRID for a in KRR_A_GRID]


def _cv_score_single(x, y, groups, n_folds=5, alpha=1e-6):
    """单特征的**训练侧** 5 折 CV MSE（group 感知）。用于 B2 选特征。

    ★ 选特征只能用训练侧 CV；在测试集上挑特征 = 用测试集选模型（作弊）。
    """
    folds = _kfold_by_group(groups, len(y), k=n_folds)
    errs = []
    for f in folds:
        m = np.ones(len(y), dtype=bool)
        m[f] = False
        if m.sum() < 3 or (~m).sum() < 1:
            continue
        Xs, Xt = _center(x[m], x[~m])
        w = _ridge_fit(Xs, y[m], alpha)
        errs.append(float(np.mean((y[~m] - _ridge_pred(w, Xt)) ** 2)))
    return float(np.mean(errs)) if errs else np.inf


def fit_predict(kind, Xtr, ytr, Xte, groups=None, n_folds=5):
    """折内 CV 选超参 → 训练 → 预测。**测试集绝不参与选模型**。

    ★ 标准化与 RBF 尺度 `g0` 都在**同一份标准化后的训练集**上计算
      （曾经写错过：CV 里 `g0` 取自未标准化数据、预测时取自标准化数据 ⇒
       CV 与最终模型不是同一个模型）。
    ★ **退化模型必须被剔除**：核宽选得过大时预测恒为常数（`R²` 恰好 = 0），
      这种超参在折内 CV 上可能"看起来还行"，必须显式拒绝。
      判法：把整训练集拟合后，预测的标准差 `< 1e-3 · std(y)` 即视为常数预测。
    """
    mu, sd, keep = _prep_train(Xtr)
    Ztr, nclip_tr = _apply_prep(Xtr, mu, sd, keep)
    Zte, nclip_te = _apply_prep(Xte, mu, sd, keep)
    # ★ v27：数据导出的 g0 只作**诊断**（确认预注册网格把它包住了），不参与选 hp
    g0_data = 1.0 / max(_median_pos_sqdist(Ztr), 1e-12)
    folds = _kfold_by_group(groups, len(ytr), k=n_folds)
    ystd = float(np.std(ytr)) or 1.0
    cands = []
    for hp in _hp_grid(kind):
        pf = _fit_one(kind, Ztr, ytr, hp)
        p_full = pf(Ztr)
        degen = float(np.std(p_full)) < 1e-3 * ystd
        errs = []
        for f in folds:
            m = np.ones(len(ytr), dtype=bool)
            m[f] = False
            if m.sum() < 3 or (~m).sum() < 1:
                continue
            pred = _fit_one(kind, Ztr[m], ytr[m], hp)
            errs.append(float(np.mean((ytr[~m] - pred(Ztr[~m])) ** 2)))
        sc = float(np.mean(errs)) if errs else np.inf
        cands.append((hp, sc, degen))
    good = [c for c in cands if not c[2]]
    if not good:                                   # 全都退化 ⇒ 退到强正则 ridge
        good = [(hp, sc, d) for (hp, sc, d) in cands if kind == "ridge"] or cands
    order = sorted(good, key=lambda c: c[1])          # 按折内 CV 升序
    best = order[0]
    pred_te = _fit_one(kind, Ztr, ytr, best[0])(Zte)
    # ★ v27 鲁棒性修改 2：把**整张 hp 网格上**的测试预测都留下（**选择仍只用折内 CV**）。
    #   调用方据此报 R² 的 min / 中位 / max —— 让"R² 对 hp 有多敏感"直接可见，
    #   而不是只报被 `argmin` 选中的那一个数（那个数在两个环境间能差 ±0.03）。
    preds_by_hp = [(c[0], float(c[1]), _fit_one(kind, Ztr, ytr, c[0])(Zte)) for c in order]
    # ⚠️ 试过并**否决**的"鲁棒化"：对折内 CV 前 5 名的预测取平均（hp-袋装）。
    #   实测**更糟**：前 5 名的**成员本身随环境变**（S2 的谱从 −0.34 跨到 +0.92，
    #   混进哪几个决定平均值）⇒ 跨环境差 0.075，比"只取 argmin"的 0.027 还大。
    #   ★ 结论：**只有"成员固定"的统计量才跨环境稳** —— 即整张网格的
    #   min/中位/max（中位数实测只差 0.006–0.011）。所以鲁棒口径用**谱中位数**，
    #   不用袋装（见 `eval_split` 的 `hp_spec` 与终判里的"谱中位口径"）。
    return pred_te, dict(kind=kind, hp=best[0], inner=best[1],
                         g0_data=float(g0_data),
                         n_degen_rejected=sum(1 for c in cands if c[2]),
                         n_feat_dropped=int((~keep).sum()),
                         n_clipped_test=nclip_te,
                         preds_by_hp=preds_by_hp,
                         test_pred_std=float(np.std(pred_te)))


def param_features(lam, v, w):
    """**只用参数**的特征（B1 用）——不含任何 OBC 观测量。"""
    gm = w * (1.0 + np.sqrt(max(0.0, 1.0 - lam ** 2))) / 2.0
    return np.array([
        1.0, lam, lam ** 2, lam ** 3, lam ** 4,
        np.sqrt(max(0.0, 1.0 - lam ** 2)), 1.0 - lam,
        (1.0 - lam) * np.log(max(1.0 - lam, 1e-12)),
        gm, gm - v, gm / v, (v + w), (v + w) * np.sqrt(max(0.0, 1 - lam ** 2)),
        (v + w) * (1 - lam), np.sqrt(max(0.0, w * w - v * v)),
    ], dtype=float)


CLOSED_FORMS = {
    "(v+w)√(1−λ²)": lambda lam, v, w: (v + w) * np.sqrt(max(0.0, 1 - lam ** 2)),
    "(v+w)(1−λ)": lambda lam, v, w: (v + w) * (1 - lam),
    "(v+w)−λ": lambda lam, v, w: (v + w) - lam,
    "GM+w−v": lambda lam, v, w: w * (1 + np.sqrt(max(0.0, 1 - lam ** 2))) / 2 + w - v,
    "√(w²−v²) 常数": lambda lam, v, w: np.sqrt(max(0.0, w * w - v * v)),
    "v+w 常数": lambda lam, v, w: v + w,
}


def bootstrap_ci(y, p1, p2, n_boot=2000, seed=0):
    """配对 bootstrap：`R²(p1) − R²(p2)` 的 95% CI（重采样测试行）。"""
    rng = np.random.default_rng(seed)
    n = len(y)
    d = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if np.allclose(yb, yb[0]):
            d[b] = 0.0
            continue
        d[b] = _r2(yb, p1[idx]) - _r2(yb, p2[idx])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi)


def bootstrap_ci_r2(y, p, n_boot=2000, seed=1):
    """`R²` 本身的配对 bootstrap 95% CI。"""
    rng = np.random.default_rng(seed)
    n = len(y)
    d = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        d[b] = 0.0 if np.allclose(yb, yb[0]) else _r2(yb, p[idx])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi)


# ══════════════════════════════════════════════════════════════════════ main

def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--N1", type=int, default=8000)
    ap.add_argument("--N2", type=int, default=96000)
    ap.add_argument("--nE", type=int, default=121)
    ap.add_argument("--min-run", type=int, default=DEFAULT_MIN_RUN)
    ap.add_argument("--reuse-labels", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    w = 1.0
    v = 0.7
    EMAX = 2.3
    EF = np.linspace(0.0, EMAX, args.nE)
    dE = float(EF[1] - EF[0])

    lams = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.97, 0.98]
    alphas = [ALPHA_G, SQRT2_M1, 0.37, 0.7548776662466927, 1.0 / np.pi]
    phis = [0.0, np.pi / 2, np.pi / 4, 3 * np.pi / 4]
    Ls = [16, 24, 32, 48]
    if args.quick:
        lams = [0.20, 0.50, 0.70, 0.90, 0.98]
        alphas = [ALPHA_G, SQRT2_M1]
        phis = [0.0, np.pi / 4]
        Ls = [16, 32]
        args.n_boot = min(args.n_boot, 200)

    # 先探一次特征维度（**不要**在文档里硬写个数：特征块改过两次，硬写会漂移）
    _nfeat = features(Ls[0], v, w, 0.5, ALPHA_G, 0.0)[1].size

    say("=" * 100)
    say("tier1_mobility_edge_inference.py —— Tier-1 MVP：有限 OBC 可观测 → 体态迁移率边 ε_c")
    say("=" * 100)
    say(f"  标签：ε_c(λ,α) = 稳健扩展区上界（转移矩阵，N1={args.N1}, N2={args.N2}, nE={args.nE}, "
        f"dE={dE:.4f}, 段≥{args.min_run} 点）")
    say(f"  特征：有限 OBC 基态（U=0 精确，L ∈ {Ls}），{_nfeat} 个 L-无关特征"
        f"（spec/ent/dens/ipr）")
    say(f"  模型：Ridge + RBF 核脊回归（**折内 5 折 CV 选超参**，禁止用测试集选模型）")
    # ★ v27：把 bootstrap 重采样次数写进 log。曾经栽过：提交的那份 log 用了非默认 --n-boot，
    #   于是"log 里的 CI"与"后来按默认 n_boot 跑出来的 CI"不是同一次运行（主文档 §8.5 #30）。
    say(f"  KRR 超参网格（**预注册、与数据无关** v27）：G ∈ {KRR_G_GRID} × λ_reg ∈ {KRR_A_GRID}"
        f" 共 {len(KRR_G_GRID) * len(KRR_A_GRID)} 档；bootstrap n_boot={args.n_boot}")
    say("")
    say("  ⚠️ 已知弱点：U=0 时标签与特征来自**同一个单粒子哈密顿量**（只是无穷 N 解析侧 vs")
    say("     有限 OBC 观测侧）⇒ 硬约束 1 的'三源独立'在 Tier-1 **只做到部分**。")
    if args.quick:
        say("")
        say("  🚨 **`--quick` 只是冒烟测试，不是判决模式**：网格被砍到极小，")
        say("     回归可用的测试点只有个位数 ⇒ V0/V2 会**因样本不足而失败**，")
        say("     那些 ❌ **不构成任何科学结论**。要判决请跑默认（不加 `--quick`）。")
    say("")

    # ═════════════════════════════════════════════ B 标签表
    LABEL_CACHE = label_cache_path(args.nE, args.N1, args.N2, args.min_run,
                                   _grid_sig(lams, alphas, phis))
    say("【B】标签表 `ε_c(λ,α)`（转移矩阵，带缓存）")
    say("-" * 100)
    say(f"  缓存文件：{os.path.basename(LABEL_CACHE)}")
    keys = [(float(l), float(a), float(p)) for l in lams for a in alphas for p in phis]
    labels = {}
    cached = False
    if args.reuse_labels and os.path.exists(LABEL_CACHE):
        z = np.load(LABEL_CACHE)
        if (z["nE"] == args.nE and z["N1"] == args.N1 and z["N2"] == args.N2
                and z["min_run"] == args.min_run
                and np.array_equal(z["keys"], np.asarray(keys))):
            for i, k in enumerate(keys):
                labels[k] = dict(eps_hi=float(z["eps_hi"][i]), eps_lo=float(z["eps_lo"][i]),
                                 cover_pts=int(z["cover_pts"][i]), nseg=int(z["nseg"][i]),
                                 m_ext=int(z["m_ext"][i]), gm=float(z["gm"][i]),
                                 lam_topo=float(z["lt"][i]))
            cached = True
            say(f"  复用缓存 {LABEL_CACHE}")
    if not cached:
        t1 = time.time()
        for i, (lam, al, ph) in enumerate(keys):
            labels[(lam, al, ph)] = label_point(w, lam, al, ph, v, args.N1, args.N2, EF,
                                                min_run=args.min_run)
            if (i + 1) % 20 == 0 or i + 1 == len(keys):
                el = time.time() - t1
                say(f"    [{i+1:4d}/{len(keys)}] {el:.1f}s  ETA {el/(i+1)*(len(keys)-i-1):.1f}s")
        np.savez(LABEL_CACHE, keys=np.asarray(keys),
                 eps_hi=np.array([labels[k]["eps_hi"] for k in keys]),
                 eps_lo=np.array([labels[k]["eps_lo"] for k in keys]),
                 cover_pts=np.array([labels[k]["cover_pts"] for k in keys]),
                 nseg=np.array([labels[k]["nseg"] for k in keys]),
                 m_ext=np.array([labels[k]["m_ext"] for k in keys]),
                 gm=np.array([labels[k]["gm"] for k in keys]),
                 lt=np.array([labels[k]["lam_topo"] for k in keys]),
                 nE=args.nE, N1=args.N1, N2=args.N2, min_run=args.min_run)
        say(f"  标签表已缓存 -> {LABEL_CACHE}")
    say("")
    say(f"  {'λ':>5s} {'ε_c (α=golden,φ=0)':>20s} {'cover_pts':>10s} {'段数':>5s} "
        f"{'λ_topo':>8s} {'有扩展态':>8s}")
    for lam in lams:
        k = (float(lam), ALPHA_G, 0.0)
        L = labels[k]
        say(f"  {lam:5.2f} {L['eps_hi']:20.4f} {L['cover_pts']:10d} {L['nseg']:5d} "
            f"{L['lam_topo']:8.4f} {'是' if L['m_ext'] else '**否**':>8s}")
    n_ext = sum(1 for k in keys if labels[k]["m_ext"])
    say("")
    say(f"  有扩展态的参数点：{n_ext}/{len(keys)}（{n_ext/len(keys):.0%}）"
        f"；ε_c 为有限值的点可用于回归，其余只进二分类。")
    # α 依赖快查（同一 λ 下不同 α 的 ε_c 是否一致）
    say("")
    say(f"  —— ε_c 的 α/φ 依赖快查（同一 λ）：")
    say(f"  {'λ':>5s} {'无理 α 间 ε_c 极差':>18s} {'×dE':>6s} {'φ 间 ε_c 极差':>15s} {'×dE':>6s}")
    for lam in lams:
        e_irr = [labels[(float(lam), a, 0.0)]["eps_hi"] for a in alphas]
        e_phi = [labels[(float(lam), ALPHA_G, p)]["eps_hi"] for p in phis]
        e_irr = [x for x in e_irr if np.isfinite(x)]
        e_phi = [x for x in e_phi if np.isfinite(x)]
        s_irr = (max(e_irr) - min(e_irr)) if e_irr else float("nan")
        s_phi = (max(e_phi) - min(e_phi)) if e_phi else float("nan")
        say(f"  {lam:5.2f} {s_irr:18.4f} {s_irr/dE:6.1f} {s_phi:15.4f} {s_phi/dE:6.1f}")
    say("  （φ 只平移序列，热力学极限下 ε_c 应与 φ 无关 ⇒ 这一列应 ~0；不为 0 的部分是")
    say("    有限 L/N 噪声，正好给 S5 当'纯噪声参数'的稳健性考试。）")
    say("")

    # ═════════════════════════════════════════════ C 特征表
    say("【C】特征表（有限 OBC 基态，U=0 精确）")
    say("-" * 100)
    t1 = time.time()
    rows = []
    names = None
    blocks = None
    for L in Ls:
        for (lam, al, ph), lab in labels.items():
            nm, x, bl = features(L, v, w, lam, al, ph)
            if names is None:
                names, blocks = nm, bl
            assert nm == names, "特征名必须跨 L 一致"
            gm_fin_bonds = w * (1.0 + lam * np.cos(
                2 * np.pi * al * np.arange(L // 2) + ph))[1::2]        # 胞间键 n=1..L/2-1
            gm_fin = float(np.exp(np.log(gm_fin_bonds).mean()))
            rows.append(dict(L=L, lam=lam, alpha=al, phi=ph, x=x,
                             y=lab["eps_hi"], m_ext=lab["m_ext"],
                             topo_fin=1 if gm_fin > v else 0,
                             topo_inf=1 if lab["gm"] > v else 0,
                             group=(lam, al, ph)))
    say(f"  {len(rows)} 行 × {len(names)} 特征；用时 {time.time()-t1:.1f}s")
    say(f"  块规模：{ {k: len(vv) for k, vv in blocks.items()} }")
    X = np.vstack([r["x"] for r in rows])
    say(f"  特征矩阵 {X.shape}；有限性 {bool(np.all(np.isfinite(X)))}")
    feat_names = np.asarray(names)
    F_PRIMARY = blocks["spec"] + blocks["ent"] + blocks["dens"]
    F_ORACLE = blocks["ipr"]
    say(f"  primary 特征 {len(F_PRIMARY)} 个（spec+ent+dens）；oracle 特征 {len(F_ORACLE)} 个（ipr）")
    say("")

    # ═════════════════════════════════════════════ D 切分 × 基线
    say("【D】切分 × 基线 × 模型")
    say("-" * 100)
    Larr = np.array([r["L"] for r in rows])
    Aarr = np.array([r["alpha"] for r in rows])
    Parr = np.array([r["phi"] for r in rows])
    y = np.array([r["y"] for r in rows])
    mext = np.array([r["m_ext"] for r in rows])
    tfin = np.array([r["topo_fin"] for r in rows])
    tinf = np.array([r["topo_inf"] for r in rows])
    groups = np.array([keys.index(r["group"]) for r in rows])       # 参数点索引（可复现，不用 hash）
    Xpar = np.vstack([param_features(r["lam"], v, w) for r in rows])

    rng = np.random.default_rng(20261009)
    ug = np.unique(groups)
    rng.shuffle(ug)
    n_test_g = max(1, int(round(0.3 * len(ug))))
    test_groups = set(ug[:n_test_g].tolist())

    SPLITS = {
        "S1 参数点分组": np.array([g in test_groups for g in groups]),
        "S2 跨 L": np.isin(Larr, [32, 48]),
        "S4 跨 α": np.isin(Aarr, [SQRT2_M1, 0.7548776662466927]),
        "S5 跨 φ": np.isin(Parr, [np.pi / 4, 3 * np.pi / 4]),
    }

    def eval_split(te_mask, feat_idx=None, kind="both"):
        """返回该切分下所有基线的结果字典。"""
        fi = np.arange(X.shape[1]) if feat_idx is None else np.asarray(feat_idx)
        tr = ~te_mask
        # 只用有有限标签的行做回归
        ok = np.isfinite(y)
        trr = tr & ok
        ter = te_mask & ok
        out = dict(n_tr=int(tr.sum()), n_te=int(te_mask.sum()),
                   n_tr_reg=int(trr.sum()), n_te_reg=int(ter.sum()))
        if trr.sum() < 5 or ter.sum() < 3:
            return None
        Xtr, Xte = X[np.ix_(np.flatnonzero(trr), fi)], X[np.ix_(np.flatnonzero(ter), fi)]
        ytr, yte = y[trr], y[ter]
        gtr = groups[trr]

        # ── ML：两种模型都报，按**折内 CV** 选一个（测试集不参与）
        res = {}
        for kind_ in ("ridge", "krr"):
            p, info = fit_predict(kind_, Xtr, ytr, Xte, groups=gtr)
            spec = np.array([_r2(yte, pp) for _, _, pp in info["preds_by_hp"]], float)
            res[kind_] = dict(pred=p, inner=info["inner"], hp=info["hp"],
                              R2=_r2(yte, p), ndeg=info["n_degen_rejected"],
                              g0_data=info.get("g0_data", float("nan")),
                              spec_n=int(spec.size),
                              spec_min=float(np.min(spec)),
                              spec_med=float(np.median(spec)),
                              spec_max=float(np.max(spec)))
        out["models"] = {k: dict(R2=vv["R2"], inner=vv["inner"], hp=vv["hp"],
                                 ndeg=vv["ndeg"]) for k, vv in res.items()}
        kbest = min(res, key=lambda kk: res[kk]["inner"])
        p_ml = res[kbest]["pred"]
        out["ml_kind"] = kbest
        out["ml_hp"] = res[kbest]["hp"]
        out["ml_ndeg"] = res[kbest]["ndeg"]
        out["R2_ml"] = _r2(yte, p_ml)
        out["MAE_ml"] = _mae(yte, p_ml)
        out["pred_ml"] = p_ml
        out["ytest"] = yte
        # ★ v27 鲁棒性修改 2：R² 在**整张 hp 网格**上的谱（**选择仍只用折内 CV**）。
        #   `sel` 是被选中的那个（= R2_ml），`lo/hi` 给出"若换个 hp 会差多少"。
        out["hp_spec"] = dict(kind=kbest, n=res[kbest]["spec_n"],
                              lo=res[kbest]["spec_min"], med=res[kbest]["spec_med"],
                              hi=res[kbest]["spec_max"], sel=res[kbest]["R2"],
                              g0_data=res[kbest]["g0_data"])
        # ★ v27 追加：**鲁棒口径 = hp 谱的中位数**。它是"成员固定"的统计量
        #   （永远是整张预注册网格）⇒ 跨环境实测只差 0.006–0.011；
        #   而被 `argmin` 选中的那一个跨环境差 0.03（S2），甚至把 V2 在 ❌/✅ 之间翻。
        out["hp_med"] = res[kbest]["spec_med"]
        out["hp_lo"] = res[kbest]["spec_min"]
        out["hp_hi"] = res[kbest]["spec_max"]

        # ── B1：参数-only（Ridge + 闭式候选的仿射重标定）
        Xp_tr = Xpar[trr]
        Xp_te = Xpar[ter]
        Xs, Xt = _center(Xp_tr, Xp_te)
        bestB1, best_name, bestcv = None, None, np.inf
        for a in (1e-6, 1e-4, 1e-2, 1.0):
            w_ = _ridge_fit(Xs, ytr, a)
            cv = np.mean((ytr - _ridge_pred(w_, Xs)) ** 2)
            if cv < bestcv:
                bestcv, bestB1, best_name = cv, _ridge_pred(w_, Xt), f"Ridge(α={a:g}) 参数"
        out["B1_name"], out["B1_pred"] = best_name, bestB1
        out["R2_B1"], out["MAE_B1"] = _r2(yte, bestB1), _mae(yte, bestB1)
        # 逐闭式候选：训练集上拟合 2 参数仿射
        cf_rows = []
        lam_tr = np.array([r["lam"] for r in rows])[trr]
        lam_te = np.array([r["lam"] for r in rows])[ter]
        for nm, fn in CLOSED_FORMS.items():
            ftr = np.array([fn(l, v, w) for l in lam_tr])
            fte = np.array([fn(l, v, w) for l in lam_te])
            A = np.vstack([ftr, np.ones_like(ftr)]).T
            coef, *_ = np.linalg.lstsq(A, ytr, rcond=None)
            pc = coef[0] * fte + coef[1]
            cf_rows.append((nm, _r2(yte, pc), _mae(yte, pc), float(coef[0]), float(coef[1])))
        cf_rows.sort(key=lambda t: -t[1])
        out["closed_forms"] = cf_rows
        if cf_rows and cf_rows[0][1] > out["R2_B1"]:
            out["B1_name"] = f"{cf_rows[0][0]}（仿射重标定）"
            out["R2_B1"] = cf_rows[0][1]
        out["R2_B1_best_smooth"] = _r2(yte, bestB1)

        # ── B2：最好的单个特征（primary / oracle / all）
        # ★ **必须用训练侧 CV 选特征**。早期版本在测试集上挑 R² 最大的特征
        #   （"B2 最好 = ..."），那是**在测试集上做选择**，报出来的数被系统性抬高，
        #   而且会造出"单特征 0.84 > 全特征 0.00"这种自相矛盾的假象。
        b2 = {}
        for tag, idxs in (("primary", F_PRIMARY), ("oracle", F_ORACLE),
                          ("all", np.arange(X.shape[1]))):
            best = (None, -np.inf, np.nan)
            for j in idxs:
                j = int(j)
                cv = _cv_score_single(Xtr[:, [j]], ytr, gtr)
                if -cv > best[1]:
                    Xs2, Xt2 = _center(Xtr[:, [j]], Xte[:, [j]])
                    w2 = _ridge_fit(Xs2, ytr, 1e-6)
                    best = (feat_names[j], -cv, _r2(yte, _ridge_pred(w2, Xt2)))
            b2[tag] = best
        out["B2"] = b2

        # ── B3：阴性/上限对照（拓扑标签；同一特征与模型）
        # ★ 二分类必须用**全部**训练/测试行（不是只有有限 ε_c 的行）——
        #   否则 λ 大到"无扩展态"的点会被整批丢掉，而它们正是二分类的负类。
        Xb_tr, Xb_te = X[tr], X[te_mask]
        gb_tr = groups[tr]
        p_topo, _ = fit_predict("ridge", Xb_tr, tfin[tr].astype(float), Xb_te, groups=gb_tr)
        out["B3_acc_finite"] = _acc(tfin[te_mask].astype(float), p_topo)
        out["B3_base_finite"] = float(max(tfin[te_mask].mean(), 1 - tfin[te_mask].mean()))
        p_ti, _ = fit_predict("ridge", Xb_tr, tinf[tr].astype(float), Xb_te, groups=gb_tr)
        out["B3_acc_inf"] = _acc(tinf[te_mask].astype(float), p_ti)
        out["B3_base_inf"] = float(max(tinf[te_mask].mean(), 1 - tinf[te_mask].mean()))

        # ── 辅助二分类：是否存在扩展态（平衡准确率 + 多数类基线）
        yb = mext[te_mask]
        if len(np.unique(mext[tr])) == 2 and len(np.unique(yb)) == 2:
            pm, _ = fit_predict("ridge", Xb_tr, mext[tr].astype(float), Xb_te,
                                groups=gb_tr)
            tp = np.sum((pm > 0.5) & (yb == 1))
            tn = np.sum((pm <= 0.5) & (yb == 0))
            fnp = np.sum((pm <= 0.5) & (yb == 1))
            fp = np.sum((pm > 0.5) & (yb == 0))
            sens = tp / max(tp + fnp, 1)
            spec = tn / max(tn + fp, 1)
            out["m_ext_bal_acc"] = float(0.5 * (sens + spec))
            out["m_ext_base"] = float(max(yb.mean(), 1 - yb.mean()))
        else:
            out["m_ext_bal_acc"] = float("nan")
            out["m_ext_base"] = float(max(yb.mean(), 1 - yb.mean()))

        # ── B4：标签打乱
        rng4 = np.random.default_rng(7)
        sh = []
        for _ in range(5):
            ysh = ytr.copy()
            rng4.shuffle(ysh)
            ps, _ = fit_predict(kbest, Xtr, ysh, Xte, groups=gtr)
            sh.append(_r2(yte, ps))
        out["B4_mean_R2"] = float(np.mean(sh))

        # ── 配对 bootstrap：ML vs B1，以及 R²_ML 本身
        lo, hi = bootstrap_ci(yte, p_ml, bestB1, n_boot=args.n_boot)
        out["dR2"] = out["R2_ml"] - out["R2_B1"]
        out["dR2_ci"] = (lo, hi)
        lo2, hi2 = bootstrap_ci_r2(yte, p_ml, n_boot=args.n_boot)
        out["R2_ml_ci"] = (lo2, hi2)
        return out

    results = {}
    for nm, mask in SPLITS.items():
        say(f"  ── {nm} ──")
        if mask.sum() == 0:
            say("     （该切分没有测试点 —— quick 模式下正常）")
            say("")
            continue
        r = eval_split(mask)
        if r is None:
            say("     （有效点不足，跳过）")
            say("")
            continue
        results[nm] = r
        say(f"     训练/测试行 {r['n_tr']}/{r['n_te']}（回归用 {r['n_tr_reg']}/{r['n_te_reg']}）；"
            f"模型={r['ml_kind']} hp={r['ml_hp']}")
        say(f"     ML      R²={r['R2_ml']:+.4f}  MAE={r['MAE_ml']:.4f}"
            f"   配对 bootstrap 95% CI = [{r['R2_ml_ci'][0]:+.4f}, {r['R2_ml_ci'][1]:+.4f}]")
        say(f"     （模型对比：ridge R²={r['models']['ridge']['R2']:+.4f} "
            f"[内 CV {r['models']['ridge']['inner']:.4f}]；"
            f"krr R²={r['models']['krr']['R2']:+.4f} "
            f"[内 CV {r['models']['krr']['inner']:.4f}]；"
            f"退化超参被剔除 {r['ml_ndeg']} 个）")
        sp = r["hp_spec"]
        swing = sp["hi"] - sp["lo"]
        say(f"     ★ R² 的 hp 谱（{sp['n']} 个非退化 hp；**选择只用折内 CV**）："
            f"min/中位/max = {sp['lo']:+.4f} / {sp['med']:+.4f} / {sp['hi']:+.4f}；"
            f"选中 {sp['sel']:+.4f}；摆幅 {swing:.4f}"
            f"{'  ⚠️ 对 hp 敏感（>0.02）' if swing > 0.02 else '  ✅ 稳'}")
        say(f"       （诊断：数据导出的 g0={sp['g0_data']:.6f}；实际用**预注册固定网格** "
            f"G ∈ {KRR_G_GRID}，与数据无关。若 g0 落在网格之外，需扩网格。）")
        say(f"     ML(鲁棒)  R²(谱中位)={r['hp_med']:+.4f}   "
            f"（成员固定 ⇒ 跨环境只差 ~0.01；而上面「选中」那个跨环境能差 0.03、V2 会翻）")
        say(f"     B1 参数 R²={r['R2_B1']:+.4f}  MAE={r['MAE_B1']:.4f}  [{r['B1_name']}]"
            f"（其中纯平滑 Ridge: R²={r['R2_B1_best_smooth']:+.4f}）")
        for tag in ("primary", "oracle", "all"):
            fn_, cvsc, tesc = r["B2"][tag]
            say(f"     B2 单特征({tag:7s}) 训练侧CV 选出 = {str(fn_):<20s} "
                f"→ 测试 R²={tesc:+.4f}（该特征训练侧 CV MSE={cvsc:.4f}）")
        say(f"     B3 拓扑对照（同一特征）：有限 GM 判据 acc={r['B3_acc_finite']:.3f}"
            f"（多数类基线 {r['B3_base_finite']:.3f}）；渐近 GM 判据 acc={r['B3_acc_inf']:.3f}"
            f"（基线 {r['B3_base_inf']:.3f}）")
        say(f"     辅助二分类 m_ext：平衡 acc={r['m_ext_bal_acc']:.3f}"
            f"（多数类基线 {r['m_ext_base']:.3f}）")
        say(f"     B4 打乱标签 R²={r['B4_mean_R2']:+.4f}")
        say(f"     ΔR²(ML−B1) = {r['dR2']:+.4f}  配对 bootstrap 95% CI = "
            f"[{r['dR2_ci'][0]:+.4f}, {r['dR2_ci'][1]:+.4f}]")
        say(f"     闭式候选前三：")
        for nm2, s2, m2_, c0, c1 in r["closed_forms"][:3]:
            say(f"        {nm2:<16s} R²={s2:+.4f}  MAE={m2_:.4f}  （仿射 {c0:+.4f}·f {c1:+.4f}）")
        say("")

    # ═════════════════════════════════════════════ E 预注册判决
    say("【E】预注册判决")
    say("-" * 100)
    def g(nm, key):
        return results.get(nm, {}).get(key, float("nan"))
    v0 = g("S1 参数点分组", "R2_ml")
    v1 = g("S2 跨 L", "R2_B1")
    m2 = g("S2 跨 L", "R2_ml")
    m2ci = results.get("S2 跨 L", {}).get("R2_ml_ci", (np.nan, np.nan))
    m4 = g("S4 跨 α", "R2_ml")
    m4ci = results.get("S4 跨 α", {}).get("R2_ml_ci", (np.nan, np.nan))
    d2 = g("S2 跨 L", "dR2")
    d2ci = results.get("S2 跨 L", {}).get("dR2_ci", (np.nan, np.nan))
    d4 = g("S4 跨 α", "dR2")
    d4ci = results.get("S4 跨 α", {}).get("dR2_ci", (np.nan, np.nan))
    v3 = results.get("S2 跨 L", {}).get("B2", {}).get("all", (None, np.nan, np.nan))[2]
    v3p = results.get("S2 跨 L", {}).get("B2", {}).get("primary", (None, np.nan, np.nan))[2]
    v4 = g("S1 参数点分组", "B4_mean_R2")
    v5 = m2

    def mark(cond):
        return "✅ 通过" if cond else "❌ 未通过"

    say("  ★ 判据结构（关键：**ML 看不到参数 λ，B1 直接拿到 λ**）")
    say("     ⇒ ΔR² = R²_ML − R²_B1 是「无参数反演 vs 有参数拟合」之差，回答的是")
    say("       「需不需要 ML」，**不是**「可观测量里有没有信息」。两个问题必须分开报：")
    say("         Q1 可观测量里有没有 ε_c 的信息 → 看 R²_ML 的**绝对值**（且须跨 L/跨 α 成立）")
    say("         Q2 已知 (v,w,λ) 时还需不需要 ML  → 看 R²_B1")
    say("")
    say(f"  V0 自检      S1 的 ML R² = {v0:+.4f}  （要求 ≥ 0.90）            {mark(v0 >= 0.90)}")
    say(f"  V1 (α)判死   B1（**有 λ**）在 S2 的 R² = {v1:+.4f}")
    say(f"               （≥0.95 ⇒ 代理模型框架(α)死；**不杀** 观测反演框架(β)）  "
        f"{mark(not (v1 >= 0.95))}")
    ok_v2 = (m2 >= 0.85 and np.isfinite(m2ci[0]) and m2ci[0] > 0.50) and \
            (m4 >= 0.85 and np.isfinite(m4ci[0]) and m4ci[0] > 0.50)
    say(f"  V2 (β)存活   Q1：ML（**无 λ**）R²(S2) = {m2:+.4f} "
        f"CI[{m2ci[0]:+.4f},{m2ci[1]:+.4f}]；R²(S4) = {m4:+.4f} "
        f"CI[{m4ci[0]:+.4f},{m4ci[1]:+.4f}]")
    say(f"               （要求 S2 **且** S4 的 R² ≥ 0.85 且 CI 下界 > 0.50）      {mark(ok_v2)}")
    s2m = g("S2 跨 L", "hp_med")
    s4m = g("S4 跨 α", "hp_med")
    ok_v2med = (s2m >= 0.85) and (s4m >= 0.85)
    say(f"  V2·谱中位口径（★ **鲁棒口径**，但仍**不替代**上面的预注册判决）："
        f"R²(S2) = {s2m:+.4f}，R²(S4) = {s4m:+.4f} ⇒ V2 {mark(ok_v2med)}")
    say("               ⚠️ 为什么必须同时报它：预注册口径（`argmin` 选中的 hp）的 R²")
    say("                 **跨环境不稳** —— 固定网格之后两个环境仍然选出不同的 hp")
    say("                 （numpy 2.5.1 → (0.001,0.01)、1.26.4 → (0.003,0.1)，测试 R² 0.834 vs 0.861），")
    say("                 因为相邻 hp 的**折内 CV 分数差小到不可分辨**、而测试 R² 能差 0.03。")
    say("                 ⇒ S2 恰好落在 0.85 门槛两侧 ⇒ **V2 在预注册口径下不可判定**；")
    say("                   谱中位口径（成员固定、跨环境只差 ~0.01）给出稳定答案。")
    say(f"  V2b 对比     Q2：ΔR²(S2) = {d2:+.4f} CI[{d2ci[0]:+.4f},{d2ci[1]:+.4f}]；"
        f"ΔR²(S4) = {d4:+.4f} CI[{d4ci[0]:+.4f},{d4ci[1]:+.4f}]")
    say("               （ΔR² > 0 ⇒ 可观测量比'已知 λ'信息更多；≈0 ⇒ 两者等效；<0 ⇒ 观测侧有损）")
    say(f"  V3 平凡      单特征最好 R²(all={v3:+.4f}, primary={v3p:+.4f})  "
        f"（≥0.95 ⇒ 老毛病）  "
        f"{mark(np.isfinite(v3) and np.isfinite(v3p) and max(v3, v3p) < 0.95)}")
    say(f"  V4 无效      B4 打乱标签 R² = {v4:+.4f}  （要求 ≤ 0.05）            {mark(v4 <= 0.05)}")
    say(f"  V5 判死路径  S2 的 ML R² = {v5:+.4f}  （<0.50 ⇒ Tier-2 不值得做）     "
        f"{mark(v5 >= 0.50)}")
    say("")
    say("  ── 结论模板（按上面自动填） ──")
    if not (v0 >= 0.90):
        say("  ⇒ **V0 未过**：流水线/标签有问题，**先修，不要下任何科学结论**。")
    else:
        if v1 >= 0.95:
            say("  ⇒ **V1 触发：代理模型框架 (α) 判死**。仅含 (v,w,λ) 的解析竞争者已能解释 ε_c")
            say("     到 R²≥0.95 ⇒ 「用 ML 当 ε_c 的代理模型」没有价值。**这不杀** (β)。")
        else:
            say(f"  ⇒ V1 未触发：B1（有 λ）也只到 R²={v1:+.4f} ⇒ ε_c **不是** (v,w,λ) 的光滑函数，")
            say("     或该函数极难拟合 ⇒ 标签本身有非平凡结构。")
        if ok_v2:
            say("  ⇒ **V2 通过：(β) 观测反演成立** —— ML **只凭有限 OBC 可观测**（且不知道 λ）")
            say("     就能跨 L、跨 α 达到 R²≥0.85。这正是实验侧的真实处境。")
            if not (v3 < 0.95 and v4 <= 0.05):
                say("     ⚠️ 但 V3/V4 有异常（单特征就够 / 打乱标签也有 R²）⇒ 先查泄漏再采信。")
            else:
                say("     且单特征不够、打乱无效 ⇒ 结论可信。")
                say("     ⇒ 价值最高的一步：**Tier-2（U≠0 + DMRG）**——特征来自真正的多体关联态，")
                say("       同时补上'标签与特征同源'的独立性缺口。")
        elif v5 < 0.50:
            say("  ⇒ **V2 未过且 V5 触发**：ML 跨 L 的 R²<0.50 ⇒ 有限尺寸可观测**不足以**反演")
            say("     热力学极限迁移率边 ⇒ **Tier-2 不值得做**（最省的判死路径）。")
        else:
            say(f"  ⇒ **V2 未过、V5 未触发**（ML R² = {v5:+.4f}，介于 0.50 与 0.85 之间）：信息在，")
            say("     但不够。固定动作：(i) 加大 L 范围；(ii) 增加特征块；")
            say("     (iii) 把标签从单个 ε_c 换成**扩展窗口的分段结构**（单标量丢掉了多段信息）。")
    say("")
    say(f"总用时 {time.time() - t0:.1f}s")
    say("=" * 100)

    with open(OUT_LOG, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    # 结果落盘（供画图/复现）
    dump = {}
    for nm, r in results.items():
        tag = nm.split()[0]
        for k in ("R2_ml", "MAE_ml", "R2_B1", "MAE_B1", "dR2", "B4_mean_R2",
                  "m_ext_bal_acc", "m_ext_base", "B3_acc_finite", "B3_acc_inf",
                  "hp_med", "hp_lo", "hp_hi"):
            dump[f"{tag}_{k}"] = r[k]
        dump[f"{tag}_dR2_ci"] = np.asarray(r["dR2_ci"])
        dump[f"{tag}_R2_ml_ci"] = np.asarray(r["R2_ml_ci"])
        dump[f"{tag}_ytest"] = r["ytest"]
        dump[f"{tag}_pred_ml"] = r["pred_ml"]
        dump[f"{tag}_pred_B1"] = r["B1_pred"]
        for tg in ("primary", "oracle", "all"):
            dump[f"{tag}_B2_{tg}_R2"] = r["B2"][tg][2]
            dump[f"{tag}_B2_{tg}_name"] = r["B2"][tg][0]
        for kk in ("ridge", "krr"):
            dump[f"{tag}_R2_{kk}"] = r["models"][kk]["R2"]
    dump["feat_names"] = feat_names
    dump["rows_L"] = Larr
    dump["rows_lam"] = np.array([r["lam"] for r in rows])
    dump["rows_alpha"] = Aarr
    dump["rows_phi"] = Parr
    np.savez(OUT_NPZ, **dump)
    print(f"\n[log] {OUT_LOG}\n[npz] {OUT_NPZ}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
