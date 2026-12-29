# QCNN-11 正式档：isoTNS sign + xrow，g=0.02、jitter 0.3（过渡带档）

结果文件：`results/qcnn11_formal_g002_jitter03/qcnn11_compare_3x3_s17_20261228_154633.json`
运行：2026-12-28 15:46 完成，status=ok，elapsed=4017.7s（≈67 分钟），96 cells / 24 points，cache_entries=20。

固定配置：3×3 PBC、16/class、8 测试组（16 测试样本）、Gtr 2/4/8、`--shots-grid 64,256`（特征端每样本每轴）、`--swap-shots-grid 8,16,32,64`（swap 核每对）、seeds 17/29/41/59、epochs 60、`--dataset iso --iso-label sign --iso-g 0.02 --iso-jitter 0.3 --feature-arm xrow`。

## 1. 监督学习器（4 seeds 均值 ± seed-std；null = 标签置换）

### 特征端（xrow；每个 (shots, Gtr) 4 seeds）

| 学习器 | 64 shots Gtr2/4/8 | 256 shots Gtr2/4/8 | 24 点均值 | null 均值 |
|---|---|---|---|---|
| feature_ridge | 0.53/0.50/0.52 | 0.64/0.55/0.53 | 0.544 | 0.479 |
| classic_cnn | 0.50/0.62/0.48 | 0.58/0.53/0.48 | 0.534 | 0.497 |
| qcnn_pooling | 0.45/0.45/0.45 | 0.66/0.50/0.62 | 0.523 | 0.484 |
| classical_rbf_svm | 0.50/0.55/0.58 | 0.56/0.47/0.58 | 0.539 | 0.487 |
| classical_knn | 0.41/0.67/0.59 | 0.55/0.45/0.55 | 0.536 | 0.484 |
| histogram_kernel_svm | 0.45/0.44/0.52 | 0.47/0.42/0.52 | 0.469 | 0.477 |

seed-std 均值约 0.07–0.12；所有特征学习器都在 null ± 0.06 内，**xrow 在 g=0.02 的 64/256 shots 仍处死区**（与标定一致：xrow+ridge 要到 1024–4096 shots 才起跳）。

### swap-test 核（`fidelity_kernel_svm_swap{k}`，每对 k shots；每个 (k, Gtr) 4 seeds）

| swap shots | Gtr2 | Gtr4 | Gtr8 | 均值 | seed-std 均值 | null 均值 |
|---|---|---|---|---|---|---|
| 8 | 0.55 | 0.58 | 0.59 | 0.573 | 0.028 | 0.516 |
| 16 | 0.56 | 0.58 | 0.61 | 0.583 | 0.041 | 0.521 |
| 32 | 0.62 | 0.67 | 0.70 | 0.667 | 0.078 | 0.557 |
| 64 | 0.66 | 0.73 | **0.81** | 0.734 | 0.089 | 0.531 |

- 这是本项目第一条**清晰单调**的 swap 曲线：8→16 几乎平（机会水平，0.55–0.61 vs null 0.52），32 开始抬头，64 在 Gtr=8 达到 0.81（超过 null≈0.53 约 3σ），Gtr=2/4 为 0.66/0.73。
- exact fidelity 核（statevector oracle）**全 96 cells 1.000**，无梯度。
- null 均值 0.52–0.56（91 个点），说明 0.81 不是置换噪声。

## 2. 聚类（转导式，全部 32 样本；每 (shots, Gtr) 4 seeds 相同因不依赖训练切分）

| 方法 | 64 shots | 256 shots | 24 点均值 |
|---|---|---|---|
| classical_kmeans_features (xrow) | pur 0.58, ARI −0.00 | pur 0.54, ARI −0.02 | pur 0.559, ARI −0.013 |
| kernel_kmeans_exact | pur 1.00, ARI 1.00 | pur 1.00, ARI 1.00 | 1.000 / 1.000 |
| kernel_kmeans_swap64 | pur **0.90**, ARI **0.73** | pur 0.90, ARI 0.73 | 0.898 / 0.727 |

## 3. N80（summary `n80` 字段，target=0.8）

| 学习器 | Gtr2 | Gtr4 | Gtr8 |
|---|---|---|---|
| fidelity_kernel_svm_swap（合并 family） | not_reached | not_reached | **59.1 pair-shots**（interpolated） |
| 所有 xrow 特征学习器 | not_reached | not_reached | not_reached |
| fidelity_kernel_svm_exact | N/A（oracle） | N/A | N/A |

## 4. 诊断（kernel_diagnostics，96 cells）

- exact：within 0.9999 / between 0.9947，gap 0.0052，effective rank 1.01（两类在核空间几乎重合，但核 SVM 仍 1.00——低维分离、高维不可见）；
- histogram：within 0.274 / between 0.274，无信息（老 0.50 的根因）；
- swap8：within 1.000 / between 0.995，effective rank 1.004（噪声把核变成近似单位阵，但 8 shots 的 SVM 仍只有 0.57）。

## 5. 耗时与账本

- 训练合计：qcnn_pooling 921s、classic_cnn 914s、其余学习器（ridge/SVM/kNN/核）均 <2s（合计约 2.7s）；特征 281.8s、数据集 20.2s、exact 核 26.7s、swap 0.1s，总 4017.7s（余下为 C-CNN 初始化/评估开销）。

## 6. 结论（过渡带框架下）

1. **过渡带内终于出现了可比较的单调曲线**：swap 核在 g=0.02 的 32→64 shots 从 0.67 爬到 0.73，Gtr=8 的 59 pair-shots 达到 0.8（N80）。这验证了“g 是有效难度旋钮、jitter 不是”。但 N80 只在 Gtr=8 可测——Gtr 轴 2→4→8 的 swap 曲线也基本平行（0.66/0.73/0.81），说明训练组仍是次要轴。
2. **xrow 特征端仍在死区**（0.52–0.54 vs 0.50，seed-std 0.08–0.12）：g=0.02 把特征端信号压得太低，256 shots 远不够；对照标定，ridge 要到 1024–4096 shots。**所以本档还没有“同一 shot 窗口里的 CNN/QCNN vs 量子核交叉”**——xrow 需另跑 1024/4096 shots 档才能进过渡带。
3. **精确 oracle 依旧无梯度（1.000）**；histogram 核依旧无信息；两者都按叙事要求同时报告，不当成模型能力结论。
4. **聚类侧得到第一个非平凡量子结果**：kernel_kmeans_swap64（无监督、无标签、只读 64 pair-shots 的近似核）purity 0.90 / ARI 0.73，而 classical k-means 在 xrow 特征上是机会水平（pur 0.56 / ARI −0.01）。注意二者输入不同（swap 核 vs xrow 特征），只能说明“swap 64 的核携带可分结构、xrow 64 shots 不携带”。
5. **公平性**：swap 的 shot 是每对 64 次（C(32,2)×64 ≈ 31.7k 次测量，见 ledger），xrow 是每样本每轴 shot（n_train×3×shots；Gtr8/64 为 16×3×64=3072 次）；同 shot 预算下 swap 比 xrow 多 ~10 倍测量次数。若要“等总测量预算”对比，应按 `total_train_measurements` 归一（swap N80=59 pair-shots → C(16,2)×59≈7080 次总测量）。

## 7. 下一步候选（待定）

- 若要填完对照表：加一条 `--shots-grid 1024,4096` 的特征端档（只跑 xrow：ridge/CNN/QCNN/rbf/knn，可 `--swap-shots-grid 0` 省时间），把 xrow 也推入过渡带——这是唯一还缺的那半条曲线。
- 或就此收尾：三条叙事已齐（oracle 饱和 / swap 过渡带 / xrow 死区），写进研究报告。
