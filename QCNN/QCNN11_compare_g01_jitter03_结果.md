# QCNN-11 正式档结果：isoTNS sign（g=0.1，jitter 0.3）+ xrow 特征臂

结果文件：`results/qcnn11_formal_g01_jitter03/qcnn11_compare_3x3_s17_20261226_110655.json`

## 运行概况

- 96 cells / 24 points（shots 8,16,32,64 × swap 0,64 × Gtr 2,4,8 × seeds 17,29,41,59），测试组 8（16 个测试样本），60 epochs，feature_arm xrow，`--iso-g 0.1 --iso-jitter 0.3`。
- elapsed 1780.6s（≈29.7 分钟），比预估 70–90 分钟快；缓存 36 条（`cache_entries`）。
- 另测了 clustering（classical k-means on xrow；kernel k-means on exact / swap 核），transductive，全部 32 样本、2 簇。
- 未加 `--include-equivariant/--include-nonlocal`，所以本次不含 equivariant_qcnn / nonlocal_qcnn。

## 主表：Gtr 平均后的 shots 曲线（4 seeds 均值 ± seed-std 均值）

| 学习器 | 8 shots | 16 shots | 32 shots | 64 shots | null（平均） |
|---|---|---|---|---|---|
| feature_ridge | 0.578±0.20 | 0.510±0.17 | 0.661±0.13 | 0.656±0.11 | 0.49 |
| classic_cnn | 0.609±0.14 | 0.510±0.12 | 0.594±0.15 | 0.672±0.15 | 0.52 |
| qcnn_pooling | 0.599±0.14 | 0.505±0.15 | 0.656±0.13 | 0.714±0.07 | 0.50 |
| classical_rbf_svm | 0.573±0.17 | 0.516±0.11 | 0.604±0.13 | 0.630±0.09 | 0.50 |
| classical_knn | 0.536±0.20 | 0.547±0.10 | 0.589±0.12 | 0.651±0.11 | 0.50 |
| histogram_kernel_svm | 0.396±0.07 | 0.484±0.08 | 0.573±0.07 | 0.474±0.07 | 0.53 |
| fidelity_kernel_svm_exact | 1.000±0.00 | 1.000±0.00 | 1.000±0.00 | 1.000±0.00 | 0.54 |
| fidelity_kernel_svm_swap64 | 1.000±0.00 | 1.000±0.00 | 1.000±0.00 | 1.000±0.00 | 0.51 |

- 表中每格是对 Gtr=2/4/8 的均值；null 是 label-permutation 的均值（单格范围 0.34–0.69，16 个测试样本、4 seeds 下离散很大）。
- 逐 Gtr 数字：exact / swap64 在所有 Gtr 全部 1.00；xrow 各臂没有随 Gtr 单调上升，64 shots 的 Gtr 顺序基本是 2/4/8 混排。

## 聚类（Gtr 平均）

| 方法 | 8 shots | 16 shots | 32 shots | 64 shots |
|---|---|---|---|---|
| classical_kmeans_features（purity / ARI） | 0.67 / 0.10 | 0.54 / −0.02 | 0.67 / 0.12 | 0.76 / 0.27 |
| kernel_kmeans_exact（purity / ARI） | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| kernel_kmeans_swap64（purity / ARI） | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |

## 核诊断与资源账本

- exact fidelity 核：组内 0.9968、组间 0.8646（gap 0.132）、effective rank 1.15（近乎 rank-1，两类之间有干净的间隔）。
- histogram 核（退化对照）：组内 0.1489、组间 0.1484（无信息）、effective rank 18.3。
- timing 累计：dataset 35.2s，feature 660.4s，exact kernel 23.7s，swap kernel 0.1s；CNN 训练 282.1s，QCNN 训练 229.9s，其他学习器合计约 3.5s，聚类约 10.8s；其余约 535s 为 null 重训等开销。
- 参数量：classic_cnn 289，qcnn_pooling 88，feature_ridge 54，classical_rbf_svm 220–880（= n_sv×(d+1)），kNN 216–864；kernel SVM 的 `n_parameters` 字段实为 `K_train` 元素数（16/64/256），不是模型参数量，D4 应看 `n_support_vectors`（4/8/14.5）。

## 结论

1. **核方法在全部点位饱和**：`fidelity_kernel_svm_exact` 96/96 个 cell 全 1.000，`fidelity_kernel_svm_swap64` 48/48 个 cell 全 1.000，连 Gtr=2（4 个训练样本）和 shots=8 也满分；kernel k-means 纯度=ARI=1.000（42 个 cell）。
2. **xrow 特征臂全线弱、无排序**：总体均值 ridge 0.602 / cnn 0.596 / qcnn 0.618 / rbf-svm 0.581 / knn 0.581，null 约 0.50；64 shots 最好的 qcnn 0.714±0.07 与 cnn 0.672±0.15、ridge 0.656±0.11 差在 1σ 内。Gtr 轴仍平。16 shots 出现 0.505 的低谷，属 16 测试样本×4 seeds 的噪声（单格 std 0.10–0.20）。
3. **jitter 0.3 没有让任务对核方法变难**：与 QCNN-10 的 g=0.1、jitter 0.1 相比，组间 fidelity 仍是 0.865（当时约 0.86），核方法依旧按“最邻近同态”满分分开；jitter 只把 xrow 特征端的可用信号削弱了（64 shots 从 0.72–0.84 降到 0.63–0.71）。
4. **本档不能回答“经典 CNN vs 量子核的样本效率”**：没有出现交叉点或可比较的曲线，只有一个阶段性事实——在此难度下，fidelity/swap64 核能在 4 个训练样本内做到 1.0，而 xrow 特征臂到 64 shots 仍在 0.5–0.7。histogram 核 0.396–0.573 仍属估计器退化对照。
5. **公平性提醒**：swap-test 的 64 shots 是“每对 64 次测量”，32 个样本共 496 对 → 31,744 次测量；xrow 是每样本每 shot 一组 X 基测量（3 个行均值共用）。两条 “shots” 轴的计量单位不同，`resource_ledger` 里有 `n_swap_measurements_all_samples` 与 `total_feature_shots` 可换算，正式比较必须按总测量预算归一。

## 往未饱和区走的标定（seed 17，16/class，jitter 0.3，未落盘）

| g | 组内 / 组间 fidelity（gap） | 有效秩 | exact | swap 8 / 16 / 32 / 64（Gtr 2/4/8） |
|---|---|---|---|---|
| 0.1 | 0.9969 / 0.8728（0.124） | 1.14 | 全 1.00 | 8: 0.81/0.94/1.00；16+ 全 1.00 |
| 0.05 | 0.9993 / 0.9682（0.031） | 1.03 | 全 1.00 | 8: 0.75/0.94/0.88；16: 0.81/0.94/0.88；32: 0.81/0.94/1.00；64: 1.00 |
| 0.02 | 0.9999 / 0.9950（0.005） | 1.01 | 全 1.00 | 8: 0.56/0.63/0.63；16: 0.63/0.63/0.63；32: 0.75/0.81/0.75；64: 0.75/0.94/0.88 |

xrow + ridge 在上述 g 下的 shots 需求（seed 17，Gtr 2/4/8）：

| g | 64 shots | 256 shots | 1024 shots | 4096 shots |
|---|---|---|---|---|
| 0.05 | 0.44/0.50/0.56 | 0.50/0.69/0.63 | 0.63/0.75/0.69 | 0.63/1.00/1.00 |
| 0.02 | 0.56/0.31/0.50 | 0.63/0.75/0.75 | 0.50/0.56/0.63 | 0.69/0.69/0.75 |

要点：exact fidelity 核是 oracle 上界，任何 g>0 都满分；真正能产生的梯度在 swap-test 核的 **g≈0.02–0.05 + swap shots 8/16/32/64** 之间。xrow 臂在 g=0.02 需要 1024–4096 shots 才能到 0.7 左右，这本身就是一个“测量预算差”的事实，但必须按总测量数归一后再讲效率。

## 建议的下一步（二选一，待确认）

- **推荐：小网格补 swap 梯度**（不跑 exact 的重复点，但 runner 会照常算，开销很小）：
  `--iso-g 0.02 --iso-jitter 0.3 --shots-grid 64,256 --swap-shots-grid 8,16,32,64 --n-train-groups 2,4,8 --seeds 17,29,41,59`
  = 2×3×4×4=96 cells，估计 30–45 分钟（缓存后更少）。同时把 xrow 臂的 64/256 shots 也覆盖到。
- **或先只做叙事收敛**：把本轮记为“kernel 饱和上界 + xrow 弱信号”的负结果，不再补跑；D2/D3 的结论停在“当前难度下量子核远高于 xrow 臂，但无法比较样本效率曲线”。

## 覆盖的维度（D1–D12）

| # | 维度 | 本轮状态 |
|---|---|---|
| D1 | 精度 + null | 已测（16 测试样本、4 seeds；std 0.07–0.20，无法分辨 <0.1 差异） |
| D2 | 训练样本效率 | 已测 Gtr 2/4/8，均平；无曲线 |
| D3 | 测量 shot 效率 | 特征 shots 8/16/32/64 已测；swap 仅 64 且恒 1.0；**未形成梯度**（g=0.02 标定可产生） |
| D4 | 参数/模型规模 | 已记录（见上；kernel SVM 的 n_parameters 字段语义需注意） |
| D5 | 时间成本 | 已记录 elapsed 1780.6s 与分项（见上） |
| D6 | 统计显著性 | 4 seeds、16 测试样本；null 范围 0.34–0.69，分辨率不足 |
| D7 | 等变先验收益 | 本轮未测（未加 include 开关；QCNN-10 已负结果） |
| D8 | 非局域性/输入公平性 | 已标注：kernel 臂用全态 fidelity，xrow 臂只有行 X 串均值；不同输入信息量 |
| D9 | 噪声/OOD | 未测（单一 g=0.1、jitter 0.3、noise=0） |
| D10 | 无监督聚类 | 已测；kernel k-means 1.00、classical k-means（xrow 特征）0.54–0.76；输入表示不同，只作方向性参照 |
| D11 | 可解释性/结构 | 已记录核诊断（within/between、effective rank、support vectors）；无额外分数 |
| D12 | 规模扩展 | 未做（4×4 为 2^32 维态） |

## 后续衔接（2026-12-26 补）

- 本轮定性为“核饱和上界 vs xrow 弱信号”，无交叉点；过渡带（phase-diagram）框架、各方法过渡带位置表、N80 指标定义与 `xblk` 物理纠错见 `QCNN10_sign_xrow_收尾对照.md` 的“过渡带（phase-diagram）框架与 N80”节。
- `kernel_compare.py` 之后每次运行都会在 summary 输出 `n80`（`--n80-target`，默认 0.8）；本档 points 复算：xrow 各学习器全部 `not_reached`，swap family N80=64 `at_or_below_min_grid`，exact 为 `not_applicable_statevector_oracle`——与本文件结论一致。
- 下一档若补 `g=0.02`（`--iso-g 0.02 --iso-jitter 0.3`，swap shots 8/16/32/64、特征 shots 64,256），`n80` 会自动给出 swap 与 xrow 的过渡带标量，用于按总测量数归一的样本效率比较。
