# QCNN-11：g=0.02、jitter 0.3 走完过渡带——xrow 特征端 vs swap-test 核 交叉对照总表

三份正式档合并（2026-12-29 补 D7 档）：

| 文件 | 内容 | 耗时 |
|---|---|---|
| `results/qcnn11_formal_g002_jitter03/qcnn11_compare_3x3_s17_20261228_154633.json` | swap 8/16/32/64 × shots 64/256 × Gtr 2/4/8 × 4 seeds = 96 cells / 24 points | 4017.7s（≈67 分钟） |
| `results/qcnn11_formal_g002_jitter03_xrow_hi/qcnn11_compare_3x3_s17_20261228_224322.json` | shots 256/1024/4096 × swap=0（仅 exact oracle）× Gtr 2/4/8 × 4 seeds = 36 cells / 9 points | 2720.5s（≈45 分钟） |
| `results/qcnn11_formal_g002_jitter03_d7/qcnn11_compare_3x3_s17_20261229_121442.json` | 仅 shots=4096 × swap=0 × Gtr 2/4/8 × 4 seeds，加 `--include-equivariant --include-nonlocal`（D7）= 12 cells / 3 points | 350.8s（≈5.8 分钟） |
| `results/qcnn11_formal_g002_jitter03_d7/qcnn11_compare_3x3_s17_20261229_163859.json` | **同命令的重复运行**（12 cells / 3 points，627.6s）——逐位等同 121442 档；保留为确定性证据（2026-12-29 16:38 用户复跑） | 627.6s |

共同配置：3×3 PBC、iso sign、|g|=0.02、jitter 0.3、xrow 特征臂、16/class、8 测试组（16 测试样本）、seeds 17/29/41/59、epochs 60、2 簇。

## 1. 两条曲线（4 seeds 均值；null ≈ 0.48–0.56）

### xrow 特征端（每样本每轴 shots；Gtr 2/4/8）

| shots | feature_ridge | classic_cnn | qcnn_pooling | classical_rbf_svm | classical_knn | histogram | null 均值 |
|---|---|---|---|---|---|---|---|
| 64 | 0.52 | 0.54 | 0.45 | 0.54 | 0.56 | 0.47 | ≈0.49 |
| 256 | 0.57 | 0.53 | 0.59 | 0.54 | 0.52 | 0.47 | ≈0.48 |
| 1024 | 0.58 | 0.55 | 0.58 | 0.49 | 0.56 | 0.51 | ≈0.52 |
| 4096 | **0.71** | **0.72** | **0.72** | **0.76** | **0.74** | 0.58 | ≈0.51 |

- 64→1024 shots 全在机会水平（0.45–0.59 vs null 0.48–0.52，seed-std 0.06–0.15），**死区**一直延伸到 1024；
- **4096 shots 是特征端第一次整体起跳**：五个学习器 0.71–0.76，对 null 0.49–0.53 明显分离；seed-std 0.08–0.11。
- 架构对比：4096 时 classic_cnn 0.724±0.11、qcnn_pooling 0.724±0.08、ridge 0.714±0.09——**三者差 ≤0.01，无排序**；rbf/knn 甚至略高（0.76/0.74）。Gtr2/4 在 4096 时也都在 0.64–0.77，说明特征端已经不再需要 8 个训练组才起飞。
- **D7（等变/非局域）同一 4096 档**（`d7` 档追加）：等变 0.641/0.609/0.641、非局域 0.672/0.656/0.609（Gtr 2/4/8）仍矮于 qcnn 0.688/0.688/0.797 与 cnn 0.641/0.688/0.844——见 §0b。

### swap-test 核（每对 shots；Gtr 2/4/8）

| swap shots | Gtr2 | Gtr4 | Gtr8 | seed-std 均值 | null 均值 |
|---|---|---|---|---|---|
| 8 | 0.55 | 0.58 | 0.59 | 0.03 | 0.516 |
| 16 | 0.56 | 0.58 | 0.61 | 0.04 | 0.521 |
| 32 | 0.62 | 0.67 | 0.70 | 0.08 | 0.557 |
| 64 | 0.66 | 0.73 | **0.81** | 0.09 | 0.531 |

### 并排看（取同 g、同 jitter、同 seeds、同切分）

| 侧 | 预算 | 准确率（4-seed 均值） |
|---|---|---|
| swap 核 | 16 pair-shots | ≈0.58 |
| swap 核 | 32 pair-shots | ≈0.67 |
| swap 核 | 64 pair-shots | ≈0.73（Gtr8 0.81） |
| xrow+ridge/CNN/QCNN | 1024 sample-shots | ≈0.55 |
| xrow+ridge/CNN/QCNN | 4096 sample-shots | ≈0.72（Gtr8 0.80–0.84） |
| equivariant_qcnn / nonlocal_qcnn（xrow） | 4096 sample-shots | ≈0.63 / 0.65（Gtr8 0.64 / 0.61） |

**结论**：xrow 的过渡带在 1024→4096 shots 之间，swap 核的过渡带在 32→64 pair-shots 之间。两条曲线在同一准确率水平（≈0.73）上并排出现，但预算刻度差约 64 倍（4096/64），且若要按总测量数归一：xrow@Gtr8/4096 = 16×3×4096 = 196,608 次；swap@Gtr8/59 pair-shots = C(16,2)×59 ≈ 7,095 次，**差约 28 倍**。在等准确率（≈0.81）处：swap N80=59.1 pair-shots≈7.1k 测量 vs xrow N80≈3373–3761 shots≈162k–181k 测量，同样差 ~25 倍。也就是说：在 g=0.02 这一档，达到同一个 0.8 精度，**保真度（swap）核需要的总测量数比 xrow 特征端少一个多数量级**——这是本项目第一条真正“换方法就变预算”的证据。

## 0b. D7 补点：等变/非局域 QCNN（4096 shots、xrow 臂、4 seeds）

命令：`kernel_compare.py --lx 3 --ly 3 --n-samples-per-class 16 --n-test-groups 8 --n-train-groups 2,4,8 --shots-grid 4096 --swap-shots-grid 0 --seeds 17,29,41,59 --epochs 60 --dataset iso --iso-label sign --iso-g 0.02 --iso-jitter 0.3 --feature-arm xrow --include-equivariant --include-nonlocal --output-dir results/qcnn11_formal_g002_jitter03_d7`

| 学习器 | Gtr2 | Gtr4 | Gtr8 | 参数量 | null 均值 |
|---|---|---|---|---|---|
| feature_ridge | 0.625±0.133 | 0.703±0.068 | 0.813±0.063 | 54 | ≈0.50 |
| classic_cnn | 0.641±0.135 | 0.688±0.117 | 0.844±0.070 | 289 | ≈0.53 |
| qcnn_pooling | 0.688±0.088 | 0.688±0.077 | 0.797±0.081 | 88 | ≈0.48 |
| **equivariant_qcnn** | 0.641±0.081 | 0.609±0.112 | **0.641±0.068** | 97 | ≈0.48 |
| **nonlocal_qcnn** | 0.672±0.027 | 0.656±0.094 | **0.609±0.120** | 205 | ≈0.59 |

- 两个 D7 网络在 Gtr=4/8 一路掉到 0.61–0.66，seed 间波动大（std 0.07–0.12），**N80 全为 not_reached**（4096 仍是唯一网格点）。
- 与 xrow_hi@4096 的公共学习器逐位相等（确定性复现）；耗时 elapsed 350.8s，其中 equivariant 2.8s + nonlocal 3.2s 训练合计，特征主耗时在 4096 采样。
- 结论：**D7（等变/非局域）在 4096-shots 的 xrow 特征端没有带来超过普通 CNN/QCNN 的收益**——与 QCNN-7/8 的负结果一致；五模型 4096 档内部仍无架构排序（qcnn 0.797 / cnn 0.844 / ridge 0.813 的 Gtr8 全高于两个 D7 网络）。

## 2. N80 汇总（target=0.80）

| 学习器 | Gtr2 | Gtr4 | Gtr8 | Gtr8 总训练测量数 |
|---|---|---|---|---|
| fidelity_kernel_svm_swap | not_reached | not_reached | **59.1 pair-shots** | ≈7,095 |
| fidelity_kernel_svm_exact | N/A（oracle） | N/A | N/A | — |
| feature_ridge | not_reached | not_reached | **3761 shots** | ≈180,531 |
| classic_cnn | not_reached | not_reached | **3373 shots** | ≈161,925 |
| qcnn_pooling | not_reached | not_reached | 未达（0.797，差 0.003） | 196,608 @4096 |
| classical_rbf_svm | not_reached | not_reached | 未达（0.766） | 196,608 @4096 |
| classical_knn | not_reached | not_reached | 未达（0.766） | 196,608 @4096 |
| histogram_kernel_svm | not_reached | not_reached | not_reached（0.641） | — |

注：qcnn 的 4096 shots / Gtr8 为 0.796875，距 0.8 只差一个样本（4-seed 均值），N80 标 not_reached 是网格/阈值边界效应；rbf/knn 同。

## 3. 聚类（hi 档只跑 swap=0，故无 quantum swap k-means；xrow 的 classical k-means 随 shots 变化）

| shots | classical_kmeans_features (xrow) pur / ARI | kernel_kmeans_exact pur / ARI | kernel_kmeans_swap64（lo 档） |
|---|---|---|---|
| 256 | 0.54 / −0.02 | 1.00 / 1.00 | 0.90 / 0.73 |
| 1024 | 0.60 / 0.04 | 1.00 / 1.00 | — |
| 4096 | 0.77 / 0.29 | 1.00 / 1.00 | — |

xrow 无监督聚类到 4096 shots 才到 0.77/0.29，仍低于 kernel_kmeans_swap64 的 0.90/0.73（后者只用 64 pair-shots）。

## 4. 物理诊断（两份一致）

- exact：within 0.9999 / between 0.9947，effective rank 1.01（g=0.02 处两组态几乎正交于同一低维子空间，但核 SVM 仍全 1.000）；
- histogram：within≈between≈0.32/0.27，无信息（老 0.50 的根因）；4096 shots 时它靠噪声爬到 0.58–0.64，仍远低于其他方法；
- swap8：within 1.000 / between 0.995（近单位阵噪声，8 shots 的 SVM 仅 0.57）。

## 5. 耗时（hi 档）

训练合计：classic_cnn 519.7s、qcnn_pooling 496.5s、其余 <2s；特征 631.3s、数据集 36.4s、exact 核 19.1s；总 2720.5s。总特征采样：4096 shots × Gtr2/4/8 × 4 seeds 共 12 个 (Gtr, seed) 组合，每次全样本 32×3 路串抽样。

## 6. 叙事（过渡带框架下的最终形态）

1. **g=0.02、jitter 0.3 是第一个把两条方法过渡带同时放进可测窗口的档位**：swap 32→64 过带；xrow 1024→4096 过带。
2. **等精度下 swap 核的总测量预算比 xrow 特征端低 ~25 倍**（0.8 处 7.1k vs 162k–181k；0.73 处 64 pair-shots/约 7.7k 全样本 vs 4096 sample-shots/196.6k）。这是“量子核在测量受限任务上更省测量”的第一条定量证据（限于本题的保真度核与 xrow 臂）。
3. **在特征端内部仍无模型排序**：4096 shots 下 ridge 0.714 / classic_cnn 0.724 / qcnn_pooling 0.724，差在 1σ 内；**等变/非局域版本已补跑（§0b，4096 档）：0.641/0.609/0.641 与 0.672/0.656/0.609（Gtr2/4/8），比普通 QCNN 更低，D7 无收益，主结论不变**。
4. **exact oracle 恒 1.0、histogram 恒接近机会**：两条对照路线都按叙事要求保留，不作为模型能力结论。
5. **聚类侧**：kernel_kmeans_swap64（无监督）0.90/0.73 ≥ classical k-means(xrow) 的 0.77/0.29（4096 shots 时），与监督侧方向一致。
6. **局限**：64 倍/25 倍的差距是“测量次数”层面，未计入 swap-test 需要 2 份态、36 qubits 的 2 次复制与长程 SWAP 门电路开销；xrow 的 shot 是单态三轴采样。若要做完整的 sample-efficiency 声明，应把这篇写成“在同一 shot 统计模型下的测量数对比”，并注明 oracle（exact）与 swap 的差距。

## 7. 可选下一步

- 若还要把“同 shot 预算”讲干净：加一档 jitter=0.1（更易）看两曲线是否进一步左移，不值得（g 已控难度）；
- ~~若要补等变/非局域 QCNN 在 4096 shots 的点：`--include-equivariant --include-nonlocal`，只跑 4096 shots。~~ **已跑（§0b，2026-12-29，350.8s），结论：D7 无收益、主结论不变。**
- 否则本轮实验线（QCNN-10/11）可以收尾，进入写报告阶段。
