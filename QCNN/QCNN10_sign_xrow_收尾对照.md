# QCNN-10 正式档收尾对照：isoTNS sign 标签 + xrow 特征臂

日期：2026-12-26（收尾整理）；同日加叙事修正。
数据源：`results/qcnn10_formal_sign_g02_xrow/qcnn5_efficiency_3x3_s17_20261225_171912.json`（g=0.2，3978.5s）与 `results/qcnn10_formal_sign_g01_xrow/qcnn5_efficiency_3x3_s17_20261225_215938.json`（g=0.1，3826.1s）。

## 叙事修正（2026-12-26，先读；下方表格与数字保持原样）

1. **`supervised_quantum_kernel` 恒为 0.50 不能读作“量子核方法无效”。** 它是本实现的一个估计器失效：efficiency_run 里的量子核用的是有限 shot 全基直方图 Bhattacharyya 核（X/Y/Z 三轴 × shots，18 qubit 下 2^18 个 bin，256 shots 最多覆盖 256 个 bin），重叠估计退化到常数，与真实分类能力无关。正式结果里这一列只能读作“本版 kernel 臂不可用”，不能用于任何“CNN/QCNN vs 量子核”的比较。
2. **精确 fidelity 核下结果是另一幅图景（只读参考，非正式对照）。** 仓内 `learning_baselines.SupervisedQuantumKernel.fit` 的精确 statevector fidelity 核（K(i,j)=|⟨ψ_i|ψ_j⟩|²）在同一批数据（4 seeds、同切分、同 jitter 0.1）上复测：g=0.2 与 g=0.1 的 Gtr=2/4/8 全部 1.00（仅 4 个训练样本）。这是 oracle 上界，说明该数据的态几何本身对 fidelity 核极友好（组内 ≈0.999 vs 组间 0.54@0.2 / 0.87@0.1），不能替代需要 shot 的公平对照。
3. **正式结论中凡涉及“量子核”的句子都要带这一保留：** 当前 data 上只能断言“linear ridge 与 CNN/QCNN 类在 xrow 特征下无稳定排序、瓶颈在 shot 统计”；“量子核与 CNN/QCNN 的 sample-efficiency 对比”尚未成立，须等 shot-based swap-test 核（2 份态、36 qubits、每对给 fidelity 的带噪估计）接入后再讲。
4. **后续新模块的叙事要求：** 任何新的“CNN + 量子核 / 量子 k-means”对比都要同时报 (a) 直方图核（说明其失效边界）、(b) 精确 fidelity 核（oracle 上界）、(c) shot-based swap-test 核（公平样本效率轴）三条，并把数据换到未饱和区（见文末），否则所有强工具都打满 1.0。
5. **补充发现（2026-12-26 实现新模块时）：** `pilot_run._accuracy` 以 `scores >= 0.5` 判正类，适合概率/回归输出，但 SVM `decision_function` 的正类阈值是 `score > 0`；旧 `efficiency_run` 的 kernel accuracy 因此用了 0.5 阈值。当时 histogram 核分数近 0、SVM 预测全为同一类，均衡测试集下两种阈值都给出 0.50，故不影响本页结论；新 `kernel_compare` 统一用 `signed_accuracy`（`score > 0`），历史结果口径不改。

## 固定配置（两条仅 `--iso-g` 与输出目录不同）

| 项 | 值 |
|---|---|
| 晶格 / 比特数 | 3×3 PBC / 18 qubits |
| 数据 | `--dataset iso --iso-label sign --iso-g {0.2, 0.1} --iso-jitter 0.1`，每类 16 组共 32 样本，组间 jitter 独立、label0_sector 全局固定 |
| 特征臂 | `--feature-arm xrow`：每行水平边 X 串均值写入该行 lx 个水平边的 X 槽，其余 0（非局域诊断臂，非公平优势声明） |
| 切分 | 测试组固定 4 组（8 样本，单样本步长 0.125）；训练组数 Gtr ∈ {2, 4, 8}（分别 4/8/16 训练样本，每类成对） |
| shots 网格 | 16 / 64 / 256（每轴每样本） |
| 模型 | ridge、classic_cnn、qcnn_pooling、equivariant_qcnn、nonlocal_qcnn、supervised_quantum_kernel，均 60 epochs，4 seeds（17/29/41/59），null = 训练标签置换 |

## 主结果（4 seeds 均值；每格依次为 Gtr=2 / 4 / 8）

### sign |g| = 0.2

| 学习器 | 16 shots | 64 shots | 256 shots |
|---|---|---|---|
| ridge | 0.59 / 0.56 / 0.50 | 0.72 / 0.84 / 0.88 | 0.75 / 0.97 / 1.00 |
| classic_cnn | 0.66 / 0.50 / 0.59 | 0.88 / 0.84 / 0.84 | 0.88 / 0.97 / 1.00 |
| qcnn_pooling | 0.75 / 0.75 / 0.66 | 0.72 / 0.88 / 0.91 | 1.00 / 1.00 / 1.00 |
| equivariant_qcnn | 0.56 / 0.59 / 0.63 | 0.84 / 0.75 / 0.91 | 1.00 / 1.00 / 1.00 |
| nonlocal_qcnn | 0.69 / 0.56 / 0.56 | 0.78 / 0.78 / 0.88 | 0.97 / 1.00 / 1.00 |
| supervised_quantum_kernel † | 0.50 / 0.50 / 0.50 | 0.50 / 0.50 / 0.50 | 0.50 / 0.50 / 0.50 |
| null 范围（全格） | 0.38–0.59 | 0.41–0.59 | 0.22–0.59 |

### sign |g| = 0.1

| 学习器 | 16 shots | 64 shots | 256 shots |
|---|---|---|---|
| ridge | 0.53 / 0.56 / 0.56 | 0.62 / 0.78 / 0.72 | 0.75 / 0.81 / 0.84 |
| classic_cnn | 0.41 / 0.50 / 0.62 | 0.84 / 0.75 / 0.81 | 0.88 / 0.88 / 0.78 |
| qcnn_pooling | 0.50 / 0.59 / 0.66 | 0.81 / 0.75 / 0.78 | 0.91 / 0.91 / 0.91 |
| equivariant_qcnn | 0.47 / 0.50 / 0.59 | 0.69 / 0.72 / 0.69 | 0.84 / 0.78 / 0.88 |
| nonlocal_qcnn | 0.38 / 0.62 / 0.69 | 0.72 / 0.78 / 0.72 | 0.84 / 0.91 / 0.84 |
| supervised_quantum_kernel † | 0.50 / 0.50 / 0.50 | 0.50 / 0.50 / 0.50 | 0.50 / 0.50 / 0.50 |
| null 范围（全格） | 0.38–0.72 | 0.34–0.69 | 0.31–0.56 |

### 对 Gtr 再平均的 shots 曲线

| 学习器 | g=0.2: 16 / 64 / 256 | g=0.1: 16 / 64 / 256 |
|---|---|---|
| ridge | 0.552 / 0.812 / 0.906 | 0.552 / 0.708 / 0.802 |
| classic_cnn | 0.583 / 0.854 / 0.948 | 0.510 / 0.802 / 0.844 |
| qcnn_pooling | 0.719 / 0.833 / 1.000 | 0.583 / 0.781 / 0.906 |
| equivariant_qcnn | 0.594 / 0.833 / 1.000 | 0.521 / 0.698 / 0.833 |
| nonlocal_qcnn | 0.604 / 0.812 / 0.990 | 0.562 / 0.740 / 0.865 |
| supervised_quantum_kernel † | 0.500 / 0.500 / 0.500 | 0.500 / 0.500 / 0.500 |
| null 均值 | 0.481 / 0.552 / 0.471 | 0.540 / 0.542 / 0.435 |

† 该行恒 0.50 是有限 shot 全基直方图 Bhattacharyya 核在 18 qubit 下的估计器退化，**不是**量子核方法的性能结论；精确 fidelity 核只读复测见文末附注与开头的叙事修正。

## 结论

1. **shots 轴是唯一稳定清晰的轴**：16 → 64 → 256，所有学习器（`supervised_quantum_kernel` 除外，见叙事修正与附注 †）单调上升；g=0.1 是难度右移版本——16 shots 仍在机会水平（真实 0.38–0.69，部分格 null 反超真实，纯 8 样本噪声），64 shots 弱分离（真实 0.62–0.84 vs null 0.34–0.69），256 shots 清晰分离但**未饱和**（真实 0.75–0.91 vs null 0.34–0.56）。g=0.2 在 256 shots 全部饱和到 0.97–1.00。
2. **Gtr 轴平坦**：两档、各 shots 下，4 → 8 → 16 训练样本都没有稳定提升。jitter ±10% 使同标签的不同组态几乎相同（组内 fidelity ≈ 0.999），增加训练组只是重复同一类态，信息增量近似 0；瓶颈在单样本 shot 统计，不在训练组数。
3. **架构间无稳定排序**：在唯一未饱和的判别窗口（g=0.1、64–256 shots），线性 ridge（0.62–0.84）与 classic_cnn（0.75–0.88）、qcnn_pooling（0.75–0.91）、equivariant（0.69–0.88）、nonlocal（0.72–0.91）差值全在 1σ（std 0.05–0.20）内。qcnn_pooling 在 256 shots 的 0.91 略高，但不显著。
4. **总体判断**：xrow 臂下 sign 标签是“线性可读、测量受限”的任务——线性 ridge 就能打到与其他模型同样的水平；数据不支持任何“量子架构优势”或样本效率优势的主张，只支持“学习器随 shots 单调提升、模型类无关”。**该判断只覆盖本版特征臂与经典/条款类学习器**，不能延伸到“量子核无效”——本版量子核臂的 0.50 是估计器失效（见叙事修正第 1–3 条）。
5. **局限**：(a) 测试集仅 8 样本、4 seeds，分辨率 0.125、1σ 约 0.05–0.15，无法分辨 <0.1 的差异；(b) `xrow` 是非局域算符诊断臂，行 X 串本身即标签载体，不是 CNN/QCNN 的公平优势声明；(c) `supervised_quantum_kernel` 恒 0.50 是本实现的估计器限制，不是量子核方法无效（见下）；(d) 本批正式档**未接入**任何可用的 quantum kernel 或 quantum k-means，因此还不存在“CNN vs 量子核/量子 k-means”的正式对照。

## 附注：kernel 恒 0.5 的真实原因（2026-12-26 只读诊断）

正式档里的 `supervised_quantum_kernel` 用的是 **有限 shot 全基直方图 Bhattacharyya 核**（`histogram_kernel_matrix`，X/Y/Z 三轴 × 256 shots → 2^18 个 bin 中最多覆盖约 256 个），重叠估计在 18 qubit 下退化，故恒 0.50。仓内 `learning_baselines.SupervisedQuantumKernel.fit` 另有一条**精确 statevector fidelity 核**（K(i,j)=|<ψ_i|ψ_j>|²）路径，未接入 efficiency_run。临时只读复测（同样 4 seeds、同一切分、同 jitter 0.1，数据不落盘）：

- g=0.2：组内 fidelity ≈ 0.998–0.999，组间 ≈ 0.51–0.54；SVM 在 Gtr=2/4/8 全部 1.00（16 次运行）。
- g=0.1：组内 ≈ 0.9995–0.9997，组间 ≈ 0.86–0.87；Gtr=2/4/8 同样全部 1.00。
- 即：真正的量子核（fidelity kernel）在这个数据上只需 4 个训练样本就把 8 个测试样本全分对——比 CNN/QCNN 的 sample efficiency 高得多。但这是 exact statevector 的 oracle 值，不作正式对照；真实量子实现需 swap test（36 qubits）带 shots，且组内态近同质（≈0.999）让它更接近“按态相似度做最近邻”。

## 下一阶段对比维度清单（待确认后新建模块）

回顾本项目此前（第一轮/第二轮观点 + QCNN-2/4/5/6/7/8/10 的账本与诊断）提到过的维度，并标注在新一轮“经典 CNN + 量子核 / 量子 k-means”对比中如何处理：

| # | 维度 | 此前的出处 / 已有证据 | 下一轮如何处理 |
|---|---|---|---|
| D1 | 预测精度（测试准确率，多 seed 均值±std，标签置换 null） | 从 QCNN-3 起所有对比的通例；null 在 QCNN-5 暴露过 `null=1.0` 陷阱 | 要：所有**监督**学习器（classic CNN、QCNN、ridge、经典 RBF-SVM/kNN、fidelity-kernel SVM 的 exact 与 shot-based 两版）；k-means 不适用 accuracy，改 D10 |
| D2 | 训练样本效率（样本量轴 `n_train_groups` / `n_train_samples`） | idea 4；QCNN-5~10 的 `Gtr` 轴 | 核心轴：换未饱和区，缩网格（如 Gtr 1/2/4/8 或 2/4/8），测试组 4→8 提高分辨率 |
| D3 | 测量 shot 效率（训练与推理分开：每样本每轴多少 shots；底噪） | QCNN-2 有限 shot 底噪统计；QCNN-5 `shots_grid`；arXiv:2606.28199 把“推理 shots 50→7 / 52→13”作为 sample-efficiency 指标、训练样本总量另算 | 核心轴：① 训练/特征 shots 网格（如 8/16/32/64）；② **推理 shots 单独列账**（swap-test 每对每态 shots 是量子核的真实成本） |
| D4 | 参数/模型规模效率 | QCNN-5 `resource_ledger.n_parameters`（classic CNN 289、QCNN 88、equiv 97、nonlocal 205、ridge 18）；kernel 记 `n_support_vectors` | 要：所有可训练学习器的参数量 + kernel 支持向量数 + k-means 簇中心数 |
| D5 | 训练/推理时间与总计算成本 | QCNN-5 `train_time_sec`；QCNN-10 发现非训练开销 2800s/条被低估 | 要：统一账本（数据生成、特征/采样、kernel 矩阵构造、训练、推理各分段） |
| D6 | 统计显著性与稳健性（seed 方差、标签置换 null、多种子一致性） | QCNN-4/5 起；QCNN-5 的 null=1.0 事件 | 要：保留并扩大（测试组 4→8 = 16 样本，seeds 4→6 或 8）；报 null 分布而非单值 |
| D7 | 对称性/等变先验的收益（架构归纳偏置） | 第二轮观点“等变 QNN 对 QCNN 的精度等提升”；QCNN-7（equivariant 负结果）、QCNN-8（nonlocal 负结果） | 已有负结果，不再开大网格；新一轮保留 qcnn_pooling/classic_cnn 作参照即可，不把等变当新卖点 |
| D8 | 非局域性/输入公平性（标签信息是否在输入里） | QCNN-6 local/nonlocal/both；QCNN-10 的 xrow 警告 | 作为**约束**而非分数：所有学习器共享同一 shot 输入；继续标注 xrow 是非局域诊断臂、非公平优势声明 |
| D9 | 噪声/分布外泛化（`--noise`、`--iso-jitter`、不同 g、不同晶格） | QCNN-1 `--noise 0.2`；efficiency_run 已有 `--noise`/`--iso-jitter`/`--iso-g` | 轻量：只选一档 OOD 检查（如 jitter 0.3 或 noise 0.1），不做全网格 |
| D10 | 无监督聚类质量（量子 k-means 专属） | 此前**没有**这个维度（仓内无 k-means 实现；`QKM.py` 是 KTA/特征诊断） | 要：簇纯度（=Hungarian 匹配准确率）、ARI、NMI；配经典 k-means（同一特征）对照；聚类不接触标签，故不设标签置换 null（purity 机会水平为多数类比例） |
| D11 | 决策可解释性/结构可读性（支持向量数、核矩阵谱、簇结构、感受野） | QCNN-4 曾记录 `n_support_vectors`；QCNN-7 环级统计头 | 记录为主（不造“可解释性分数”）：支持向量数、核谱/有效秩、簇纯度表 |
| D12 | 系统规模扩展（2×2→3×3→4×4 / 更多 qubits） | QCNN-1/2 做过 2×2 与 3×3；2606.28199 报告 N 依赖 | 本轮**不做**：4×4 是 2^32 维态，成本不可接受；写进局限 |

### 与上一版“下一步候选”的衔接

- 新模块若开工（建议名：`quantum_kernel_tools.py` + `kernel_compare.py`）：线性核/精确 fidelity 核（oracle 参考）、**shot-based swap-test 核**（公平成本轴）、核 k-means 与经典 k-means；覆盖 D1–D6、D8、D10，D7/D9/D11 轻量记录，D12 不做。
- 未饱和区建议：g=0.1 附近、jitter 0.1→0.3（或 0.5，让组内态不再 0.999 同质）、shots 网格压到 8/16/32/64、Gtr 2/4/8、测试组 8、seeds 6–8；先加数据集与 xrow 缓存，再开正式网格。
- 若继续在当前 xrow 数据上：只剩“把 kernel 臂换成 fidelity 版”这一处叙事修正，已在开头修正；再叠难度档或加网络无新信息。

### 实现状态（2026-12-26，已确认并落地）

- 新增 `quantum_kernel_tools.py`（自检 `py -3.13 quantum_kernel_tools.py` 通过）：精确 fidelity 核 `fidelity_kernel_matrix`；shot-based swap-test 核 `swap_test_fidelity_matrix`（每对 n0~Binomial(n_shots,(1+F)/2)，F_hat=2 n0/n_shots-1，clip [0,1]，对角=1）；核 SVM `fit_kernel_svm` + `signed_accuracy`；核 k-means `kernel_kmeans`；经典 k-means `classical_kmeans`；`clustering_metrics`（Hungarian purity/ARI/NMI）；`kernel_diagnostics`（within/between、effective rank、谱等）；`standardize_nonconstant`。
- 新增 `kernel_compare.py`：复用 `efficiency_run` 的数据集与有限 shot 特征口径；默认即已确认的正式网格（g=0.1、jitter 0.3、shots 8/16/32/64、swap shots 0/64、Gtr 2/4/8、测试组 8、seeds 17/29/41/59、epochs 60、xrow）；监督学习器 = feature_ridge / classic_cnn / qcnn_pooling / classical_rbf_svm / classical_knn / histogram_kernel_svm（对照）/ fidelity_kernel_svm_exact / fidelity_kernel_svm_swap{k}；无监督 = classical_kmeans_features / kernel_kmeans_exact / kernel_kmeans_swap{k}（全部样本上直推式聚类）。`input_setting.dimension_map` 标注了每个 D1–D12 对应的 JSON 字段。
- `efficiency_run.py` 增加 run 内缓存：数据集与有限 shot 特征/核 bundle 按 `(seed, dataset, iso_g, iso_label, iso_window, iso_jitter, noise)` 与 `(dkey, shots)` 缓存，同一 `(seed, shots)` 的 Gtr 扫描不再重复数据生成 / xrow / Pauli 采样；summary 增 `cache_entries`。验证：首次 14.14s、同缓存命中 0.087s、无缓存新算 5.80s，三者 cell 结果（去掉 `train_time_sec` 后）完全一致。
- 烟测证据：`results/qcnn11_smoke/qcnn11_compare_3x3_s17_20261226_102407.json`（6 样本、2 cells、45.5s）与 `results/qcnn11_smoke_multiseed/qcnn11_compare_3x3_s17_20261226_102541.json`（4 cells、2 seeds、63.2s、points n_runs=2、cache 6 entries）。烟测只验证接线：exact fidelity 核与 swap32 均可学习（组内 0.9986 vs 组间 0.8843），histogram 核无信息（组内 0.174 vs 组间 0.169），kernel k-means exact 纯度 1.0、classical k-means 0.83。
- 顺带发现：`pilot_run._accuracy` 用 `scores >= 0.5` 阈值，适合概率/回归分数，但不适合 SVM `decision_function` 的有符号分数（新模块改用 `signed_accuracy`：`score > 0`）；历史 `efficiency_run`/`compare_run` 里的 kernel accuracy 口径未改以避免破坏已完成结果的可复现性，且当时 histogram 核分数近 0、预测全同类、均衡测试集下两种阈值同为 0.50，不影响收尾结论。

## 过渡带（phase-diagram）框架与 N80（2026-12-26 补，基于 QCNN-10/11 现有结论）

**为什么需要换目标函数。** QCNN-10/11 的正式档都没有产生可排序的模型差异，原因不是模型本身，而是实验点落在“无差异区”。把 (g, shots, 特征臂, 模型类) 看成多维相空间，每个方法在其中有一条自己的 0.5→1.0 过渡带；“看不出差异”有三种互不相同的来源：

1. **饱和区**（都在 1.0）：信息足够，任何方法都能读出——信息论上必然无差异（QCNN-11 的核方法：exact 96/96 全 1.0、swap64 48/48 全 1.0，连 Gtr=2、8 shots 都满分）。
2. **死区**（都在 0.5）：信息不足，任何方法都不行——同样必然无差异（QCNN-11 的 xrow 臂：64 shots 最高仅 0.714±0.07；histogram 核恒 0.5 是退化估计器对照）。
3. **方差区**（测试 16 样本、4 seeds）：真实差异被 1σ 0.05–0.20 的噪声淹没，可用更多测试组/种子解决。
4. 只有**过渡带**的斜率承载“模型能力差异”；两个方法的过渡带必须重叠在同一 shot 窗口内，才存在可比的 sample-efficiency 交叉点。

**已踩到的坑：jitter 不是有效难度旋钮。** jitter 0.1→0.3 后组间 fidelity 仍是 0.86–0.87（gap 0.124→0.132），核方法照旧饱和；只有 xrow 端信号被削弱（64 shots 从 0.72–0.84 降到 0.63–0.71）。真正把核方法推进过渡带的是 `g`：g=0.1→0.02 把组间 fidelity 压到 ~0.995（gap 0.005），标定中 swap 核才出现梯度。

**现有数据中各方法的过渡带位置（准确率 0.8 口径）**

| 方法/臂 | 过渡带位置（每样本或每对 shots） | 证据 |
|---|---|---|
| exact fidelity SVM | 无 shot 预算（statevector oracle，恒 1.0） | QCNN-11 正式档 96/96 全 1.0 |
| swap-test 核，g=0.1 | ≤8（8 shots 已 0.81/0.94/1.00） | 标定 seed 17；正式档 swap64 全 1.0 |
| swap-test 核，g=0.02 | 约 32–64（8≈0.61、32≈0.77、64≈0.86） | 标定 seed 17，Gtr 2/4/8 |
| xrow 特征臂，g=0.1 | 约 64–256（jitter 0.1）；jitter 0.3 下 >64 未达 0.8 | QCNN-10/11 正式档；64 shots 最高 0.714 |
| xrow 特征臂，g=0.02 | >4096（4096 shots 仅 0.69–0.75） | 标定 seed 17 |
| histogram 核 | 死区（≈0.5，任意 shots） | 估计器退化对照 |

因此 g=0.02 是当前唯一已知能让 swap 核与 xrow 臂**同时落在过渡带附近**的档位；而 QCNN-10/11 两档分别把核压到饱和区、把 xrow 留在弱信号区，没有交叉点可比。

**N80：把曲线压成一个可排序标量。** 定义 N80 = 固定 Gtr 下 seed 均值准确率首次达到 target（默认 0.8）所需的最小 shot 预算，在相邻网格点间对 `log10(budget)` 线性插值。`kernel_compare.py` 的 summary 新增 `n80`（`--n80-target 0.8` 可调）：

- 每个监督学习器、每个 Gtr：`n80`、`flag`（`interpolated` / `at_or_below_min_grid` / `not_reached` / `not_applicable_statevector_oracle`）、`grid_budget`、`grid_accuracy`、`n_train_samples`、`budget_unit`、`total_train_measurements`。
- 预算轴：特征学习器（ridge/CNN/QCNN/rbf/knn/histogram 核）用 `shots_per_axis_per_sample`；swap 核自动把 `fidelity_kernel_svm_swap{k}` 合并为一个 family，用 `swap_test_shots`（每对）；exact 核标 N/A。
- 总测量数换算（公平比较用）：特征臂 `n_train × 3 × shots`（与 `resource_ledger.total_feature_shots` 同口径）；swap 臂 `C(n_train, 2) × swap_shots`。**不同计量单位不能直接比 shots，必须比总测量数或 N80 后的换算值。**
- 粗网格会截尾：`not_reached` 表示 N80 > 最大网格；`at_or_below_min_grid` 表示 N80 ≤ 最小网格。正式档若未覆盖过渡带（如 QCNN-11 的 xrow 全部 `not_reached`、swap family 为 64 `at_or_below_min_grid`），只能说明方向，不能报精确 N80。
- 聚类（D10）是另一条轴（purity/ARI），不计算 N80。

**物理前提纠错：`xblk`（2×2 块 X 边际）不成立，未实现。** 在 isoTNS（H 边索引 `x+lx*y`、V 边 `lx*ly+x+lx*y`）下：

- 真 2×2 顶点块（8 条边）的 X 基边际在 g=+0.1 与 g=−0.1 下均为严格均匀 1/256（相对均匀的 L1 偏差 ~5e-15）；块内 8 个比特的全部 255 个非空子集 X 期望均为 0。sign 信息不在任何可缩块的 X 边际里。
- 非零 X 期望只出现在非可缩的完整行/列 X 串：g=0.1 时行 [0, 0.757, 0.757]，g=−0.1 时 [0, 0.672, 0.672]（列同理；行/列 0 为 0）。因此本数据源上任何携带 sign 的 X 特征臂都必然包含整条非可缩环，标签在给出的特征上就是线性可读的——无法靠“换 2×2 块”造出“架构必须组合才能读”的臂。
- 此前 `diagnose_input` 里的 `X_marginal_L1_2x2=0.0851` 是布局错配造成的：`region_sites(3,3,2,2)` 使用 `toric_sector.edge_h/edge_v` 交错编号，得到索引集合 `{0,1,2,3,6,7,8,9}`；在 isoTNS 布局下其中 `{6,7,8}` 恰好是完整一行 y=2，差异来自该行 X 串而非 2×2 块。
- 结论：若要“标签不能线性读出”的架构测试臂，需要改**数据源**（噪声/缺陷/开边界/多扇区叠加等）或换任务，而不是在 PBC isoTNS sign 数据上继续挑 2×2 块特征。这条已作为限制写入下一轮设计。
