# QCNN 机制 pilot 项目进度

> 最后更新：2026-12-22（QCNN-0~4 已跑通；三学习器已统一有限 shot 输入，见文末王远峰 idea 记录）
> 需求来源：王远峰两轮 idea——第一轮（可追溯于项目目标与 QCNN-0 阶段计划）① QCNN 用于拓扑相变/非局域识别的合理性；② 对比经典 CNN、Q Kernel、QCNN 对以量子态为输入的相变识别。第二轮（仅当前对话口头提供，此前记忆未存）③ 等变量子神经网络/QCNN 对称性优化对精度等特征的提升；④ 不同方法的信息利用率（sample-efficiency）等各因素优势对比。当前进度对应关系见文末。
> 代码位置：`C:/Users/32493/Desktop/data_creation/QCNN`；归属 `data_creation` 仓库，不建立独立 Git 根。
> Python 3.13.5、NumPy 2.5.1、SciPy 1.18.0。

## 目标与边界

QCNN-0 是**静态逻辑扇区读取**机制 pilot，不是 TC + 外场相变分类：先核验有限晶格上自洽的约化局域基线与区间，再评估在相同被测区位下局域信息是否足够，不预设 QCNN 有优势。

- 最终模板接口应将 Hamiltonian/态制备与局域观测量、基线与学习器解耦，横场外场 TC 作为后续可替换配置，而不是写进公共接口。
- `f1_ed_pilot` 只作为 ED/RDM/核对/分组切分的实现参考，不复制其中 SSH-Hubbard 专用物理约定或历史结果。

## 当前状态

| 模块 | 状态 | 证据 |
|---|---|---|
| 目录与记忆 | 已建立 | 本文件与 `INDEX.md` |
| 模型注册表 | 已实现并验证 | `model_registry.py`；模型适配器接口；`build_model('toric_sector')` 和 8-qubit 构造通过 |
| QCNN-0 逻辑扇区数据与局域诊断 | 已运行 smoke，待扩展验证 | `toric_sector.py`、`pilot_run.py`；18q/3×3 环面、有限 shots 前的理想态与局域 checkpoint |

## 阶段计划与验收

1. QCNN-0 模板数据和局域 RDM 匹配诊断：理想逻辑扇区态、环形晶格、固定规范约定、局域张量、扰动/噪声标签及资源说明。
2. 对局域可完备性、标签/扰动可视化、分组切分、局域特征基线与打乱标签 null 做 smoke，不把结果外推为量子优势。
3. 仅当数据通过信息门槛后接入监督量子核/经典 CNN/含真 pooling 的 QCNN，并控制副本数、shots 及制备/测量成本。

### 2026-12-22 模型注册表（已实现待验证）

- 新增 `model_registry.py`：`ModelSpec` / `MODEL_REGISTRY` / `build_model`，不同物理任务通过 `build(config, seed)` 的适配器接入；当前仅有 `toric_sector` 的有限环面配置。
- 完成实际稳定子/局域 RDM 构造，并验证了 `lx=ly=3` 的 18-qubit 模板边界及 `lx=ly=2` 的 8-qubit 边界。
- 新增 `toric_sector.py`（smoke 已验证其所声明的范围）：周期性 `lx×ly` torus code 的稳定子投影与逻辑 Z 扇区、共享局部 Pauli 扰动、任意子集约化密度矩阵和 Pauli-X/Y/Z 单点特征。构造为显式稳定子校准态；**不是** equilibrium TC 有限温度/外场基态数据集或相变结果。3×3 的 18 比特理想基态：稳定子残差、逻辑 Z 残差、两扇区基态内积均约 `0.0`。
- 新增 `pilot_run.py`（smoke 已验证）：按物理 group 做训练/测试 split，局域 Pauli 特征 Ridge 基线、只在训练集内打乱的标签 null，以及 RDM 匹配、归一化和稳定子/逻辑残差诊断；结果写到脚本相邻 `results/qcnn0_*.json`，并拒绝覆盖已有文件。
- 实际运行：`pilot_run.py --lx 3 --ly 3 --n-samples-per-class 6 --n-test-groups 2 --seed 17 --output-dir results/local_rdm_check`，18qubit、12 样本、54 维特征；退出码 0，耗时约 3.0 秒；局部 RDM 配对的 Frobenius 距离最大 0.0，局域基线 accuracy=0.5，标签置换 null accuracy=0.5，归一化误差 0.0，稳定子残差/逻辑 Z 残差 0.0，两个基态内积 0.0。证据：`results/local_rdm_check/qcnn0_3x3_s17_20261222_145848.json`。
- 同日更早一次运行 `results/qcnn0_3x3_s17_20261222_145432.json` 发现当时显式 bitstring 构造的局域信息不匹配；该记录保留为已废弃的前一版校准输出，不计入当前口径。已根据格点稳定子关系改成显式稳定子投影，并重跑确认。
- 模型注册表已补成与物理任务对齐的 `logical_Z` 描述；`pilot_run.py` 清理了未用导入。随后运行 2×2/8-qubit smoke（2 samples/class、seed 3，约 0.02 秒），归一化、稳定子、逻辑 Z、局域 RDM 匹配残差均 0.0，局域特征 accuracy 0.5，标签置换 null 0.5；证据 `results/local_rdm_check/qcnn0_2x2_s3_20261222_145938.json`。语法检查通过。

## 下一步

当前 QCNN-0 数据门槛检查表明，理想逻辑扇区态的单点 RDM 完全同分布；下一步需扩展两比特 RDM 的特定局域探针、逐区匹配与非理想/非局域扰动，并明确有限 shots、噪声和同一态族的副本预算。QCNN/经典 CNN/量子核尚未接入。

### 2026-12-22 两比特 RDM 与子区域匹配（已实现待验证）

- `toric_sector.py` 新增 `local_rdm2`（所有无序比特对的两比特 RDM）、`local_rdm_subset`（任意/连续子区域 RDM）、`rdm_match_by_site_pair`（逐对 Frobenius 距离）和 `region_sites`（环面连续矩形区域边集）。
- `pilot_run.py` 新增两比特逐对匹配汇总 `local_rdm2`、子区域匹配汇总 `subregion_rdm`（区域 sites、维度、最大 Frobenius 距离、分块尺寸的纯度/秩检查），以及 `--region-width/--region-height` 可选参数；原有单点检查与输出字段保持兼容。
- 2026-12-22 运行 `py -3.13 pilot_run.py --lx 3 --ly 3 --n-samples-per-class 4 --n-test-groups 2 --seed 17 --output-dir results/qcnn1_check`（Python 3.13.5、NumPy 2.5.1；首次 `python` 入口缺 numpy，改用 `py -3.13` 后退出码 0，耗时约 5.6 秒）。18qubit、153 个无序比特对；两比特逐对 Frobenius 全部 0.0（612 条条目）；子区域 2×2 顶点块（8 比特、256 维）Frobenius 0.0；分块 purity 分别 0.5/0.25/0.125/0.015625，秩 2/4/8/256；单点、稳定子、逻辑 Z、基态正交残差均 0.0，局域基线/置换 null 准确率均 0.5。证据：`results/qcnn1_check/qcnn0_3x3_s17_20261222_151437.json`。
- 另修正 `pilot_run.py` 的相对 `--output-dir` 解析：改为相对脚本所在 `QCNN/` 目录（此前相对 CWD 导致首次输出落到会话目录 `results/qcnn1_check`）；该次运行输出的两个 JSON 仍留作对应证据。修正后以 2×2、2 samples/class、seed 3 复测，输出落到 `QCNN/results/qcnn1_smoke/qcnn0_2x2_s3_20261222_151444.json`，耗时约 0.02 秒，各项匹配残差均为 0.0。
- 另以 3×3、6 samples/class、seed 17、`--noise 0.2` 复测公共局域 Pauli 扰动场景，两比特与子区域 Frobenius 仍均为 0.0（输出目录 `results/qcnn1_noise/`）。

### 2026-12-22 QCNN-2 有限 shots 与区域扩张（已实现待验证）

- `toric_sector.py` 新增 `sample_computational_shots(states, n_qubits, n_shots, seed)`：按精确态概率独立采样计算基 shot（每样本独立、标签间不共享位串），返回位串与计数；合法性与正 shot 数校验。
- 新增 `rdm_from_counts(bitstrings, n_qubits, sites)`：由有限次计算基测量构造子区域的**经验 RDM**，为对角概率估计，非完整量子态层析；位序为请求顺序的 MSB-first。
- 设计口径：有限 shots 下经验 RDM 不再严格等于精确 RDM，配对距离由采样误差主导；报告同时给出经验 RDM 匹配统计与采样底噪参考，不能把非零距离直接解读为“局域信息不再匹配”。
- `pilot_run.py` 新增 `--shots` 及输出 `finite_shots`（多 shot 档位的经验 RDM 与精确 RDM 偏差、标签间分布距离、采样底噪参考 `sqrt((1 - sum p^2)/n_shots)` 和占比）与 `region_expansion`（连续区域从 1×1 到 2×2 顶点块的精确匹配）；`region_dims` 只是保留参数。
- 2026-12-22 运行 `py -3.13 pilot_run.py --lx 3 --ly 3 --n-samples-per-class 6 --n-test-groups 2 --seed 17 --shots 2048 --output-dir results/qcnn2_check`，退出码 0、约 8.4 秒：区域扩张 1×1/1×2/2×1/2×2（2/4/4/8 比特）精确 Frobenius 均 0.0；有限 shots 2048 与 8192 下经验 RDM 与精确 RDM 偏差约 0.091/0.089，标签间距离均值 0.0295/0.0159，均约为采样底噪的 1.3–1.4 倍，符合统计采样而非物理差异；trace 1.0。证据 `results/qcnn2_check/qcnn0_3x3_s17_20261222_152525.json`；2×2 smoke 见 `results/qcnn2_smoke/qcnn0_2x2_s3_20261222_152526.json`（0.03 秒）。
- 重要边界：`rdm_from_counts` 只估计计算基对角（经典边际），不估计相干项，不能单独探测局域相位差；有限 shots 的统计波动和 `estimate_kind` 字段已写入输出以便解释。
- 后续修正 `empirical_vs_exact` 比较口径：原来把对角经验估计和完整复 RDM 比，偏差被相干项造成的固定差（~0.09）主导；改为与精确 RDM 的对角部分比，修正后 2048/8192 shots 偏差均值降至 0.0218/0.0108，随 shots 正确缩小，证据 `results/qcnn2_check/qcnn0_3x3_s17_20261222_152548.json`。此前 `..._152525.json` 的 `empirical_vs_exact_*` 字段作废；其余字段不变。

### 2026-12-22 QCNN-3 三学习器并行对比（已实现并 smoke 验证）

- 用户确认三学习器并行：监督量子核、经典 CNN、带真实 pooling 的 QCNN；同一数据、同一 group 切分、同一局域基线与标签置换 null、同一资源账本。
- 新增 `learning_baselines.py`：`SupervisedQuantumKernel`（精确态保真度核 `|<psi_i|psi_j>|^2` + 预计算线性 SVM）、`ClassicCNN`（单比特 Pauli 序列上的两层 1D CNN）、`QCNNWithPooling`（1D 卷积耦合 + 真实 qubit 轴平均池化，逐层减半）；统一 `FitResult`（scores、参数量、训练时间、特征契约说明）。
- 新增 `compare_run.py`：共享 `build_dataset`、`_split_groups`、局域 Pauli Ridge 基线和标签置换 null；输出每模型的 accuracy、置换 null accuracy、参数量和训练时间；`--epochs` 控制 CNN/QCNN 训练轮数；相对 `--output-dir` 相对脚本目录，拒绝覆盖。
- 依赖确认（Python 3.13.5）：torch 2.11.0+cpu（无 CUDA）、qiskit 2.1.2、sklearn 1.8.0、scipy 1.18.0；未用 qiskit（量子核用 numpy 直接算保真度核）。
- 2×2 smoke（4 samples/class、2 test groups、seed 3、30 epochs，约 8.3s）：local Ridge 0.5/0.5；classic_cnn 0.5/0.5（289 参数）；qcnn_pooling 0.5/0.5（88 参数）；supervised_quantum_kernel 1.0/0.5（16 参数）。
- 3×3 smoke（6 samples/class、2 test groups、seed 17、30 epochs，约 9.1s）：local Ridge 0.5/0.5；classic_cnn 0.5/0.5（289 参数）；qcnn_pooling 0.5/0.5（88 参数）；supervised_quantum_kernel 1.0/0.5（64 参数）。
- 重要限制：smoke 中量子核 1.0 是因为精确态全局正交可分（两逻辑扇区基态正交）、且只看 4 个测试样本；CNN/QCNN 只拿单比特 Pauli 局部特征，故 0.5。这不是公平的模型优劣结论；特征契约不同需在正式比较中统一改进（例如让 CNN/QCNN 用与量子核同源的观测量/局域通道数据），且必须报告置换 null 与资源账本，不能外推量子优势。
- 已在 `compare_run.py` 输出 `input_setting.comparison_caveat` 显式标注该警示；尚未重跑（文本变更，输出字段新增）。

### 2026-12-22 QCNN-4 学习器输入契约统一（已实现并 smoke 验证）

- 目标：消除 QCNN-3 的输入口径不一致——量子核看全局精确态，CNN/QCNN 看单比特 Pauli，导致 1.0 vs 0.5 不可比。
- `toric_sector.py` 新增：`single_qubit_pauli_after_rotation(psi, n_qubits, q, axis)`（<ψ|σ|ψ>，axis 0=X,1=Y,2=Z）、`_measure_probabilities(psi, n_qubits, axis)`（三轴旋转到计算基的概率）、`sample_pauli_shots(states, n_qubits, n_shots, seed)`（同一批有限 shot 同时给出样本×3×n_qubits 单比特 Pauli 期望特征和 X/Y/Z 全基直方图计数）、`histogram_kernel_matrix(counts, n_shots, axes)`（按轴平均的 Bhattacharyya 重叠核）。
- 约定校准（单测）：单比特 |+>、|->、|+i>、|-i>、|0>、|1> 上 `single_qubit_pauli_after_rotation` 与 `_measure_probabilities` 导出的期望一致；3×3 逻辑态上 `local_pauli_features` 与 `single_qubit_pauli_after_rotation` 最大差 0.0；Bell 态实测 XX/YY/ZZ 与解析值一致。旋转符号曾反复调错，已固定为 X: |+>->|0>, |->->|1>；Y: |+i>->|0>, |-i>->|1>（bit0/bit1 为 b/a）。
- `learning_baselines.py` 的 `SupervisedQuantumKernel` 新增 `fit_kernel(k_train, y_train, k_test)`，用预计算核矩阵训练 SVM（量子核不再直接看精确态矢量）。
- `compare_run.py` 新增 `--shots`（默认 4096）：`shots>0` 时所有学习器共享同一 `sample_pauli_shots` 数据——`local_pauli_ridge`/`classic_cnn`/`qcnn_pooling` 用单比特 Pauli 期望特征，`supervised_quantum_kernel` 用同一 shot 的 X/Y/Z 直方图 Bhattacharyya 核；输出新增 `input_setting`（features/input_source/shots_per_axis_per_sample/comparison_note）。`shots=0` 回退到原精确特征路径（兼容旧行为）。
- 2×2 smoke（4 samples/class、seed 3、20 epochs、shots 2048，约 5.7s）：local Ridge 0.75/0.5；classic_cnn 1.0/0.25；qcnn_pooling 0.5/0.25；quantum_kernel 1.0/0.5。
- 3×3 smoke（6 samples/class、seed 17、30 epochs、shots 4096，约 10.9s）：local Ridge 0.5/0.25；classic_cnn 0.75/0.5；qcnn_pooling 0.5/0.75；quantum_kernel 1.0/0.5（证据 `results/qcnn4_smoke/`）。
- 边界：此时只是输入口径统一且链路跑通；样本仍极小（4/12 样本、2 测试组），置换 null 波动大，不能据此下模型优劣结论。
- 用户实跑 QCNN-4（3×3、6 samples/class、2 test groups、seed 17、30 epochs、shots 4096、`results\qcnn4_compare`，15.5767s）结果已收到：local Ridge 0.5/0.25；classic_cnn 0.75/0.5（289 参数，2.21s）；qcnn_pooling 0.5/0.75（88 参数，0.16s）；supervised_quantum_kernel 1.0/0.5（64 参数，0.009s，8 个支持向量）。与本地 `qcnn4_smoke` 一致；仍属极小样本 smoke，不能外推模型优劣。下一步待设计更大样本/多 seed 正式对比或扩大测试组。

## 王远峰 idea 与进度对应（2026-12-22 补记）

- 第一轮原始观点（用户提供）：“1. 应用QCNN对于拓扑相变（非局域特性）识别的合理性；2. 对比经典CNN, Q Kernel method, QCNN对于量子态作为输入的相变识别，跟AI讨论proposal的可行性并下一步讨论”。
- 第二轮更新原文（此前记忆未找到，当前由用户提供）：“等变量子神经网络对于QCNN等神经网络的对称性优化，对于精度等特征的提升”；“对比不同方法，信息利用率（sample-efficiency）、等各因素优势”。
- 追溯结果：搜索 `QCNN/memory`、会话工作区 `.workbuddy/memory/2026-12-22.md`、`ml-phase-model-inventory/memory` 及 `conversation_search` 均未找到第一轮 QCNN 观点原文；但第一轮观点 1（“说明是机制 pilot：局域信息控制合理后，不预设 QCNN 优势”）与观点 2（“对比监督量子核/经典 CNN/带 pooling 的 QCNN”）已在项目目标、QCNN-0 阶段计划和 QCNN-3/4 中体现，属于间接记录。
- 当前对应进度：
  - 观点 1（QCNN 对拓扑/非局域识别的合理性）：已建立 TC 逻辑扇区机制 pilot（QCNN-0~2：局域 RDM/子区域匹配、有限 shots、区域扩张），验证理想态下到 8 比特子区域局域信息与标签无关；尚未接入真实 QCNN 评估。
  - 观点 2（三学习器对比）：QCNN-3/4 已并行接入监督量子核（有限 shot 直方图核）、经典 CNN、带 pooling 的 QCNN 及局域 Tau-Ridge 基线；当前仅极小样本 smoke（12 样本、2 测试组），不能下模型优劣结论。
  - 观点 3（等变 QNN / 对称性优化）：**未开始**；当前 `qcnn_pooling` 是普通卷积+池化 CNN 变体，无对称性约束或等变结构；需新增对称性/TG 表示（平移/旋转/稳定子/逻辑算符）设计。
  - 观点 4（信息利用率 / sample-efficiency 及多因素优势）：**部分雏形，未成体系**；QCNN-2 已有有限 shots 采样底噪统计，但无“样本量/测量 shot 数-精度”学习曲线扫描；`compare_run.py` 仅输出 accuracy、参数、耗时，尚缺 sample-efficiency 实验层与统一资源账本汇总。
- 下一步待讨论/实施：在现有模块化接口上新增等变 QCNN 变体与 sample-efficiency 实验层；不改变已跑通的 QCNN-4 统一输入口径。

### 2026-12-23 QCNN-5 sample-efficiency 实验方案（已定，待实现）

- 用户确认先做 idea 4（sample-efficiency），3（等变 QCNN）后置调研。
- 已核实（只读）：`data_creation` 仓库当前分支 `main`、最新提交 `9228b4a`；`QCNN/` 整体为未跟踪 `?? QCNN/`，无 staged/commit，remote `origin` 指向 `shuixingai/ssh-hubbard-machine-learning.git`；本轮未做 Git 写操作。`_split_groups` 取 group_ids 最大的 n_test 个组作测试，故更小 `n_groups` 会改变测试集，需保持总 group 数固定再截断训练组；2×2 上已有 `_build_logical_state` 对水平/垂直晶格平移不变（overlap≈1），为 idea 3 等变结构留了入口。
- 方案：新增 `efficiency_run.py`，复用 `build_dataset`、`sample_pauli_shots`、`histogram_kernel_matrix`、`_split_groups`、`_ridge_scores`、`_accuracy` 及 `ClassicCNN`/`QCNNWithPooling`/`SupervisedQuantumKernel`。
  - 固定总样本数 `N_total`、测试组 `n_test_groups`（默认 2），对 `n_train_groups` 各档（加基线 `local_pauli_ridge` 与三学习器）截断出训练集，测试集只含测试组，避免把测试样本混入训练；测试标签/置换 null 不变（null 仅在训练集打乱）。
  - 两轴扫描：① 样本轴：固定 shots（默认 2048），扫 `n_train_groups`（建议 2/4/6/8/10，受 `N_total` 限制）；② shots 轴：固定 `n_train_groups`，扫 `shots`（建议 256/512/1024/2048/4096，默认档位 + 可由参数覆盖）。
  - 默认多 seed（建议 3 个，如 17/29/41），每个 (seed, 档位) 跑三学习器 + local Ridge，报告 accuracy 均值/标准差、置换 null 均值、参数量、训练时间及各档样本/ shot 资源（统一资源账本）。
  - 输出 JSON 到脚本相邻 `results/`，用时间戳+参数命名且拒绝覆盖；保留 `--smoke` 或小尺寸（2×2、少量档位）快速验证入口。
- 待实现后做小规模 smoke 并同步验证证据；未提交 Git。
- 2026-12-23 已新增 `efficiency_run.py`（已实现待验证）：`_evaluate_cell` 对固定总数据/测试组，按 `n_train_groups` 截断训练组并用 `train/train`、`train/test` 切片训练三学习器与 local Ridge；`--n-train-groups` 与 `--shots-grid` 两轴扫描，`--seeds` 多 seed 聚合 mean/std 与资源账本（n_train_samples/total_shots/参数/训练时间）；默认输出 `results/qcnn5_efficiency_*.json`，拒绝覆盖；`--limit-points` 调试截断。已修复初稿用 `_split_groups` 重算训练集会丢测试组顺序的问题，改为直接用总 groups 计算 test/train 索引，保证测试组固定、训练只是截断。待跑 smoke 验证。
- 2026-12-23 smoke（2×2、4 samples/class、2 test groups、n_train_groups=1,2、shots=256、seed 3、10 epochs，约 12.9s，证据 `results/qcnn5_smoke/qcnn5_efficiency_2x2_s17_20261223_150636.json`）：2 个点，n_train_groups=1 时 n_train_samples=2、total_shots=1536；n_train_groups=2 时 n_train_samples=4、total_shots=3072；三学习器与 local Ridge 结果均产出、测试样本固定为 4。另验证 `--shots-grid 64,128 --seeds 3,7`（2×2、3/class、1 test group、1 train group、5 epochs，约 5.9s）产出 2 个 shots 点、每点 n_runs=2 且聚合 mean/std 正常。
- 结论：sample-efficiency 实验层已实现并 smoke 验证；正式结论仍需更大样本/多 seed 网格，当前数字只作链路验证。未做 Git 提交。
- 用户跑 3×3 网格（8/class、2 test groups、n_train_groups=2,4,6、shots=256/1024、seeds=17,29,41、30 epochs、290.5s）发现缺陷：CNN/QCNN 在每点仅 4 个测试样本下 accuracy 是 0.25 倍数且 seed 方差大，`--n-test-groups 2` 使测试集过小；另 train_time 在 6 组=12 样本点出现 14–19s 的 CPU 负载异常尖峰。用户同意先改此缺陷。
- 2026-12-23 修改 `efficiency_run.py`：把 `--n-test-groups` 默认从 2 提到 3（每点测试样本由 4 增到 6，仍固定测试组不随扫描变化）；`--n-samples-per-class` 默认 8 保持（8 总组=每类 16 样本，3 test groups + 最多 5 train groups），并在 `train_group_grid` 中自动过滤掉超过 `N_total - n_test_groups` 的无效训练组档位（避免要求 6 train groups 而只剩 5）；`--n-train-groups` 默认改为 `2,4,5`；`--shots-grid` 默认改为 `256,1024`（不改变单 seed 默认行为）。输出新增 `valid_n_train_groups_cap` 记录。
- 2026-12-23 修复后 smoke 验证：`py -3.13 efficiency_run.py --lx 2 --ly 2 --n-samples-per-class 3 --n-test-groups 1 --n-train-groups 1,2 --shots-grid 64,128 --seeds 3,7 --epochs 5 --output-dir results/qcnn5_smoke2`，退出码 0、约 14.9s；输出 `valid_n_train_groups_cap=2`、`n_train_groups_dropped=[]`，4 个 (train_groups, shots) 点每点 `n_runs=2`，每个 cell 的 `n_test_samples=2` 固定不随扫描变化，资源账本 `total_shots` 随训练样本线性变化（2 样本 384/768，4 样本 768/1536）。证据：`results/qcnn5_smoke2/qcnn5_efficiency_2x2_s17_20261223_195636.json`。注：训练组过滤路径（`max_train_groups = n_samples_per_class - n_test_groups`、`n_train_groups_dropped`）仅经代码核对；smoke 中 `n_train_groups(1,2)` 均未超 cap=2，未实际触发 drop 分支。
- 说明：修复只改善统计分辨率（每点测试样本 4→6）与无效档位过滤，不改变模型/输入口径；正式结论仍需该更大网格实跑。
- 2026-12-23 用户实跑修复后 3×3 网格（8/class、3 test groups、train groups 2/4/5、shots 256/1024、seeds 17/29/41、30 epochs、451.08s，证据 `results/qcnn5_efficiency_v2/qcnn5_efficiency_3x3_s17_20261223_201302.json`，6 个点/18 个 cell，每 cell `n_test_samples=6`）：量子核（直方图核）在 shots=1024 下 3 个训练档 9/9 个 seed 全部 accuracy=1.0、shots=256 下 8/9（n_train_groups=2 三 seed 全 0.5）；local Ridge 各点 0.39–0.61；CNN 0.50–0.78；QCNN 0.50–0.61，均无随训练样本增加而稳定上升，方差 0.08–0.27。解释：与构造性原因一致——两逻辑扇区全局正交+每样本 3×shots 全基直方图核，样本效率天然高；但量子核 null 出现 1.0（54 个 cell 全学习器中 6 次；seed 29 的 1024 档 3 个训练档均 null=1.0），说明 4–10 个训练样本下 SVM 决策可能完全由标签驱动/与特征无关，泛化有运气成分，不能直接当作“信息利用率优势”结论。CNN/QCNN 拿到的 18 维单比特 Pauli 期望，在 TC 逻辑扇区下局域信息与标签无关（QCNN-0~2 已证），故学不到稳定信号属预期；下一步应讨论如何让 CNN/QCNN 获得可分辨特征（如多比特/子区域/逻辑算符特征）或引入非局域/等变结构（idea 3）。

### 2026-12-23 QCNN-6 补充诊断：局域 vs 非局域特征臂（实现中，待验证）

- 用户决定先补诊断、再判断切换模型还是做等变 QCNN；模型迁移（换掉 TC 逻辑扇区任务）尚未讨论。
- 动机：v2 中 CNN/QCNN 拿不到非局域信息，无法回答“是不是模型差/样本效率差”；需在同一数据、同一学习器、同一测试集/seed 下对照“局域特征（单比特 Pauli，无信息）”与“非局域特征（逻辑 Z 环 Z_h 期望，携标签信息）”。
- 实现（进行中）：
  - `toric_sector.py` 新增 `logical_z_shots(states, n_qubits, lx, ly, n_shots, seed)`：计算基下测所有边比特一次一批 shot，取水平逻辑 Z 环上 (1-2bit) 的乘积均值，返回 `(n_samples, 1)`；与单比特 Pauli 特征同一契约形式（1 维）。已通过 `_apply_pauli` 解析核对：0/1 标签对应 `exp(Z_h)=+1/-1`（2×2、3×3、2×3 均 ±1.0）；横向量子模拟已验证 Z_h 可由单比特 Z 采样重建。
  - `efficiency_run.py` 计划新增 `--feature-arm {local, nonlocal, both}`（默认 local，不改变 v2 口径），输出 `feature_arm`/additional 特征契约说明；新增 local Ridge on 非局域特征（`local_pauli_ridge` 变 `local_ridge`，保留旧字段兼容）作为“直接给定标签算符”的参照。
  - 已实现并 smoke 验证：`efficiency_run.py` 新增 `--feature-arm {local,nonlocal,both}`（默认 local 保持 v2 口径）；nonlocal 把 Z_h 均值放进单比特 Pauli 的 Z 槽（X=0,Y=0,Z=Z_h），both 为 local + Z_h 拼接（形状仍 3*nq，便于复用 CNN/QCNN 输入层）；`_evaluate_cell` 输出 `feature_arm`，summary 输出 `feature_arm` 与 `input_setting.features_for_cnn_qcnn` 按臂切换，并带 `feature_arm_note` 警示“nonlocal 是环尺寸非局域算符、直接携标签，不是 CNN/QCNN 优势结论”。量子核在所有臂下仍用同一全基直方图核（不变）。
  - smoke（2×2、3/class、1 test group、seeds 3、5 epochs、shots 64）：nonlocal 臂 tg1/tg2：ridge 1.0/1.0、cnn 1.0/1.0、qcnn 0.5/0.5、kernel 1.0/1.0（证据 `results/qcnn6_smoke_nonlocal/`，26.1s）；both 臂：ridge 1.0、cnn 0.5、qcnn 0.5、kernel 1.0（`results/qcnn6_smoke_both/`，17.5s）；local 回归（`--limit-points 1`）：ridge 0.5、cnn 0.5、qcnn 0.5、kernel 1.0（`results/qcnn6_smoke_local/`）。注意 qcnn_pooling 在 nonlocal 臂仍 0.5：其 average-pool 把 3*nq 序列压平，1 个非零特征被稀释（属架构限制，非数据问题），可在正式网格用更长训练或说明中提示。
  - 补充探查：nonlocal 臂 + `--epochs 120`（其余同 smoke，`--limit-points 1`）→ qcnn_pooling 也达到 1.0（ridge/cnn/kernel 均 1.0），说明 30 epochs 下 QCNN 在 single-feature 稀释场景只是收敛慢，不是学不到；证据 `results/qcnn6_probe_nonlocal120/`。正式网格用默认 30 epochs 时需注意 QCNN 在 nonlocal 臂可能因训练轮数不足而偏保守。
  - 另观察到：理想态下 Z_h 单 shot 即精确 ±1（std=0），所以 nonlocal 臂的 shots 轴对 Z_h 无影响、只有样本轴起作用；资源账本仍按 3 轴 shots 计（total_shots 不变），与 local/量子核一致。
  - 另记：`local_pauli_ridge` 字段名在 nonlocal/both 臂下含义变为“对该臂特征做 Ridge”，字段名沿用未改（后续若要更清晰可加 `ridge_feature_arm` 别名，暂不做以免破坏 v2 解析）。
  - 2026-12-24 用户实跑正式诊断（3×3、8/class、3 test groups、train groups 2/4/5、shots 256/1024、seeds 17/29/41、30 epochs）：
    - nonlocal 臂（`results/qcnn6_diag_nonlocal/qcnn5_efficiency_3x3_s17_20261224_085122.json`，92.2s，6 点/18 cell）：ridge 全 1.0（除 both 臂 tg2/256 的 0.89）；classic_cnn 与 qcnn_pooling 18/18 个 cell 全 1.0（含 tg2/256 样本最少点）；量子核 0.5/0.94/1.0/1.0/1.0/1.0（tg2/256 三点全 0.5，tg4/256 均 0.94）。
    - both 臂（`results/qcnn6_diag_both/qcnn5_efficiency_3x3_s17_20261224_085317.json`，90.2s）：classic_cnn 17/18 个 cell 全 1.0（仅 tg2/1024 seed41 为 0.833），qcnn_pooling 18/18 全 1.0；ridge 除 tg2/256 均值 0.89 外全 1.0；量子核同 nonlocal 臂（0.5/0.94/1.0/1.0/1.0/1.0，未变）。
    - 关键解读：① 只要 CNN/QCNN 拿到携带标签的非局域信息（Z_h 或 local+Z_h），在 4 个训练样本（tg2）就能 18/18 满分——与 v2 local 臂 0.5–0.78 对比，说明此前“学不到”完全是输入契约（单比特 Pauli 局域信息与标签无关）所致，不是模型/样本效率问题。② 理想态 Z_h 单 shot 即 ±1，故 nonlocal/both 臂的 shots 轴（256 vs 1024）对 CNN/QCNN/Ridge 无影响，样本轴也从 tg2 起就饱和 1.0——该臂是“足够信息对照”，不是“难任务上的 sample-efficiency”。③ 量子核在 tg2/256 仍只 0.5、tg4/256 0.94，说明其小样本下反而比拿到 Z_h 的 CNN/QCNN 更不稳（受 4 样本 SVM + 直方图核影响），不能据此说核有优势。④ null==1.0 在 nonlocal/both 臂也大量出现（nonlocal: cnn 6/18, qcnn 6/18, kernel 3/18, ridge 8/18；both: cnn 5/18, qcnn 5/18, kernel 3/18, ridge 2/18）——标签置换后仍满分说明这些点存在“决策边界近似标签驱动/对称性”，应警惕；尤其在 Z_h 特征下，置换标签后仍能满分的机制是特征与标签一一对应时、SVM/NN 可能靠截距/阈值翻转即可（6 个测试样本太小）。
    - 结论：诊断证明“信息是否携带”是主要矛盾，CNN/QCNN 并不比核差；下一步（等变 QCNN）的定位应是**让模型在不知道 Z_h 的情况下自己构造/学习到非局域算符**，而非“提升精度”。
    - 另：arxiv 2606.28199（Hoffmann 等，hybrid quantum-classical NN for sample-efficient recognition of topological phases，2026-06-26 投）已核对：其 sample-efficiency 结论是（相对随机 Pauli-6 测量上训练的经典网络）推理 shots 从 50→7（SC vs 1-design, N=25）、52→13（SC vs SET, N=24），训练样本总量 S_tot≈10^6 不随 N 增长（基准 N=25 需多一个数量级、SET 需 10^7）；代价是问题特定的浅层 PQC（反向表面码制备电路，深度 O(sqrt(N))）、进化策略双层优化、易陷局部极小、需重训+早停、排除临界区、仅线性后处理。与我们的 QCNN-6 互补：它用可训练测基变换把非局域信息搬到经典可读分布，与“等变 QCNN”思路同源但载体是测量基而非网络对称性。


### 2026-12-24 QCNN-7 等变 QCNN（idea 3）方案——已定，待实现

- 用户决定先做等变研究（idea 3），arXiv:2606.28199 复现后置为等变 QCNN 第一版之后的对照。
- 研究问题：在**不给逻辑-Z 先验、输入仍是单比特 Pauli（局域、与标签无关）**的条件下，能否用对称性/等变结构让网络自己发现环尺寸（非局域）关联并区分逻辑扇区；对比对象是 QCNN-5/6 的普通 QCNN（local 臂 0.5-0.61 vs nonlocal 臂 1.0）。
- 对称性分析：TC 逻辑扇区任务中，顶点 X 星算符 $A_s=\prod_{e\ni s} X_e$ 与面 Z 斑块 $B_p=\prod_{e\in p} Z_e$ 均为稳定子（本征值 +1），对标签不变；平移 $T_x,T_y$ 保持标签/稳定子；翻转逻辑 Z 环 $Z_h$ 连接两扇区。**X 方向真等变不可行**：$A_s$ 会把本征值 ±1 的标签映射翻转，故网络的等变性应施加在“邻居合并/池化 + 共享权重”层，而非在 $|\psi\rangle \mapsto U_g|\psi\rangle$ 下严格等变。
- 方案（最小可验证一版）：
  1. 新增 `equivariant_qcnn.py`：`EquivariantConv1dPooling`——教 CNN/QCNN 用**周期填充 conv1d（kernel 3、stride 1）+ 周期折叠池化**（非整倍维度也能保留平移不变性，不像原 avg-pool 在奇数 18 维时直接塌成 1），同时用**卫星物理量特征**让本地局域信号（每比特 Z 星/斑块或周期环多体期望）变成局域邻居合并时可分辨；严格保持输入为单比特 Pauli 特征（不给 Z_h）。
  2. `unequivariant_pooling_qcnn` 与现有 `QCNNWithPooling` 同参数规模同数据对比，加 `--equivariant` 入口或独立 runner。
  3. 先做 2×2（8q）与 3×3（18q）快速验证：在 local 特征臂下比较 普通 QCNN vs 等变 QCNN；理想情况等变版应显著高于 0.5（表示对称性结构能帮它把局域观测量拼成全局不变量），否则说明该层在设计上还需要引入真正非局域的合并算子。
- 关键约束：不引入参数化量子电路，不偷看 Z_h；所有对比继续用多 seed、标签置换 null、资源账本。
- 待实现：`equivariant_qcnn.py` 与 runner；smoke 验证；再决定是否推到 3×3 正式网格。

- 2026-12-24 实现 `equivariant_qcnn.py`（`EquivariantQCNN`）：输入同 QCNN-4 的 `(n,3*nq)` 单比特 Pauli 特征；全平移共享的 `rot` 线性层 + **循环卷积**（pad wrap-around）+ **循环折叠池化**（偶数长度均值折半、奇数压成 1，避免旧版 avg-pool 把 18 维压成 1 的塌缩）；头为全局均值 + 环乘积 `prod(tanh(h[:, :, 2]))`（把周期环上局域 Z 乘积拼成非局域量，但权重可学，不是标签先验）。参数 81。
- 补充物理事实（代码核对）：在 ideal TC 逻辑态上，任意竖直环的 Z 乘积期望都等于 ±1（3×3 三个 y 环全是 ±1），水平环的 Z 期望也 ±1；X 环与 2 边乘积全 0；`logical_z_residual` 早在 QCNN-5 就验证过。也就是说“逻辑环 Z 乘积”确实是无先验也能从局域 Z 期望学出的全局不变量。
- 验证：`efficiency_run.py --equivariant` 新增开关（默认关，不改变 v2/QCNN-6 口径），smoke 2×2 跑通：equivariant_qcnn 81 参、acc 0.5（5 epochs）。3×3/标准切分（5 训练组/3 测试组、shots 256、local 臂）三 seed 探针：等变 QCNN 30 epochs 均值 0.56、60 epochs 0.667；普通 QCNN 30 epochs 0.556。**未达理想**——local 特征的 Z 槽近似 0（|Z|≤0.24），环乘积特征近乎常数，故当前等变架构在“不给非局域信息”的目标下仍几乎不能区分扇区，需进一步设计真正能组合出非局域量的非局域 CNN/双线感受野。
- 下一步：设计“非局域合并”（感受野跨环、或按逻辑环模板的可学习聚合计）的等变 QCNN，再跑 3×3 正式对比（local 臂、--equivariant）。

- 2026-12-24 二次修订 `EquivariantQCNN` 读出头（删去死代码后参数 103）：`sym = [mean_feat_X, ring_prod(Z), mean(pair Z_i Z_{i+1}), mean|Z|] -> Linear(4,4) -> head`；共享 `rot` 保持平移等变。3×3 标准切分多初始化（3 个 seed × 3 初始化、shots 256、local 臂、60 epochs）仍为 0.56–0.667 均值，与普通 QCNN（0.56–0.78 均值）无显著优势。结论：**仅靠网络层对称性/环级统计，在严格局域 Pauli 特征下仍拿不到标签**；下一步要么给模型**可学习的非局域合并**（感受野跨环/双线性注意），要么承认这条路线需要先验或换任务。
- 备注：这是当前 idea 3 的负结果但属结构信息；下一步应设计“真正的非局域组合层”（不偷看 Z_h），例如共享权重的长程/环配对聚合；或改用“含非局域单调量”的任务。

- 2026-12-24 模块整理：`equivariant_qcnn.py` 重写为共享基类 `_TorchQCNNBase` + 两个变体 `EquivariantQCNN`（平移共享 rot、循环卷积、循环折叠池化、环级统计头，97 参）与 `EquivariantQCNNNonLocal`（可学习循环移位 + 环级统计头，103 参）；`efficiency_run.py --equivariant` 仍挂 `EquivariantQCNN`。3×3/标准切分/local 臂/60 epochs/3 seed×3 初始化：equiv 均值 0.667/0.5/0.5，equiv_nonlocal 0.667/0.5/0.5——**与普通 QCNN 无显著差异**。smoke 重写后 `results/qcnn7_smoke3/`（equivariant_qcnn 97 参、acc 0.5）通过。
- 负结果结论（重要）：在严格局域、label-blind 的单比特 Pauli 输入下，单靠“网络层对称性（平移共享、循环卷积/池化）+ 环级统计读出头”不足以让 QCNN 找到非局域标签——因为精确局域期望全为 0，网络无法从 0 造出信息；这与 QCNN-0~2 的“局域 RDM 与标签无关”严格一致。idea 3 的第一版（纯架构对称性）在当前任务上不成立，需转入“可学习非局域组合/或含非局域信息的输入/或换任务”。

- 2026-12-24 补充 30 epochs（默认）多初始化对比：equiv 均值 0.667/0.444/0.5，普通 QCNN 0.667/0.611/0.5——仍无优势（与 60 epochs 结论一致）。正式结论：QCNN-7 第一版（纯架构对称性 + 环级统计头）在 label-blind 局域输入下不产生样本效率提升；这与“局域 RDM 不含标签”一致，不能指望网络层对称性凭空造信息。

### 2026-12-24 QCNN-8 可学习非局域组合层（A 路径，待实现）

- 用户决定：B（arXiv:2606.28199 框架）先只写框架代码不跑算例；A（可学习非局域组合层）先做小测试/烟测，由用户执行。
- A 设计（最小可验证）：
  - 输入仍是 label-blind 的单比特 Pauli 特征（QCNN-5/6 local 臂，`(n, 3*nq)`），**不引入 Z_h**。
  - `equivariant_qcnn.py` 新增 `NonlocalQCNN`：在共享平移旋转 + 循环卷积之后，用**可学习的非局域两两交互层**——Levi-Civita 式 `u_i = w ⊙ tanh(h_i)` 后做 `mean_{i<j} u_i ⊗ u_j`（全环两两乘积，等价于可学习的非局域配对/长程感受野），再接环级统计 `[prod z, pair mean, mean|z|]` 与 `sym -> head`。
  - 输出 `NonlocalQCNN` 与 `EquivariantQCNN` 同接口，runner 通过 `--equivariant`（保留原 `EquivariantQCNN`）与新增 `--nonlocal`（挂 `NonlocalQCNN`）开关选择；默认都不开，不改变既有口径。
- A 的烟测计划（由用户跑）：2×2 短路 test 与 3×3 local 臂 `--nonlocal` 多 seed，观察是否从噪声局域特征聚出信号；若仍不行，则说明纯特征/架构路径在无噪声也 0 的设定下不可行，转入“输入需含多比特局部/子区域可测特征”或换任务。
- 待实现：`NonlocalQCNN` 类 + `efficiency_run.py --nonlocal` 开关；不运行实算（留给用户烟测）。

### 2026-12-24 QCNN-9 arXiv:2606.28199 混合 QNN 框架（B 路径，仅框架）——已实现并 smoke 验证

- 用户要求：B 先把框架写好，不跑算例。
- 论文要点（已核对）：`|psi> -> U(phi)（浅层参数化量子电路）-> 计算基测量 -> 位串 x -> 经典前馈 NN -> y(x)`；损失为二分类交叉熵；训练为两层循环：内层 Adam 训经典网络给残余代价 `C_res`，外层用进化策略更新 `phi`（`N_pop` 扰动、重新测一批位串）；论文用问题特定反向表面码电路（深度 O(sqrt(N))），对比“随机 Pauli-6 测量上训练的经典网络”。
- 框架设计（`hybrid_qnn.py`，只依赖 numpy/scipy；不预设 ED/张量网络数据）：
  - `ParametrizedCircuit`：接受任意 `(n_params, n_qubits)` 的 `U(phi)` 回调（默认给一个可扩展的浅层 `R_y(phi) + CZ(phi)` 占位实现，便于接线，不是论文的 25 比特电路）。
  - `classical_head`：单隐层 ReLU + sigmoid，输入位串（±1 编码），Keras 风格但用 numpy 实现的最小 MLP（Adam 或退化为全批梯度）。
  - `outer_loop_es`：进化策略外循环，`N_pop`、`N_it`、步长、评估集复用；返回最优 `phi`、残余代价曲线。
  - `HybridQNNClassifier.fit(x_states, y)` 端到端提供 `samples_from_states(states, phi, n_meas, basis='Z')`、`loss_bce`、`train()`。
  - 还提供 `Pauli6ClassicalBaseline`（随机 Pauli-6 测量 + 同样 MLP）作对照，参数/样本账本字段沿用 `efficiency_run.py` 风格。
- 约束：只写框架与最小 smoke 函数（不自动跑大批）；文档写明“论文用 ED 表面码态，本框架留给后续接入”。
- 已实现 `hybrid_qnn.py`（numpy+torch 环境均可用，实际只用了 numpy）：`placeholder_circuit`（R_y+ring-CZ 占位电路，参数 2n/layer；暴露 `rotation(phi)` 返回 (2^n,2^n) 酉矩阵、`apply_circuit(phi, state)` 走 O(2^n) 矢量路径）、`sample_bitstrings`、`measure_counts`、`ClassicalHead`（单隐层 ReLU+sigmoid+numpy Adam）、`ESConfig`/`HybridQNNResult`/`HybridQNNClassifier`（内层拟合经典头、外层 ES 更新 phi）、`Pauli6ClassicalBaseline`（占位采样：Z shots+每比特每 shot 公平抛币，**非**论文 Pauli-6 POVM，待接真旋转）。
- 修订记录：初稿两处缺陷已修——(1) `placeholder_circuit.rotation` 原先把 `apply_single/apply_two` 的 state 形参误传入酉矩阵（列叠加），改为在态矢上逐门施加、矩阵路径按列展开（`unitary_max_err=1.3e-15`，`matrix_vs_apply_max_err=1.1e-16`）；(2) 清理 `__init__` 中 `ClassicalHead(n_in=0)` 占位（改为 train() 时延迟构造）、删除未用的 `_measure_class`、删 `_cost` 中 `head.W1[:n_q]` 切片；`score()` 增加未训练保护。
- smoke（2×2/8q、3 samples/class、n_shots=8、inner_epochs=5、ES n_pop=2/n_iter=2/seed=0）：ES cost_history [0.656, 0.575]，phi 最大变化 1.1e-3，n_shots_total=288，0.025s；train_state_score 如 [0.40,0.57,0.38,0.58,0.32,0.59]；Pauli6 占位基线 fit_loss 0.637。证据：`results/qcnn9_hybrid_smoke.json`；顺带复测 `NonlocalQCNN` 最小 fit（2×2、3/class、1 test group、shots 64、30 epochs、seed 3）：205 参、train_acc 1.0、test_acc 1.0、1.58s、同 seed 两次结果一致（仅链路检查，样本极小，非结论）。**仅为接线验证**（占位电路、占位 Pauli-6、极小样本），非物理/样本效率结果。
- 2026-12-24 A 路径已实现并 smoke 验证：`equivariant_qcnn.py` 新增 `NonlocalQCNN`（`name=nonlocal_qcnn`，205 参：平移共享 rot + 循环卷积/池化 + 可学习嵌入 `u=tanh(embed(h))` + 全环无序两两乘积 `(sum u ⊗ sum u - sum u²)/n(n-1)` → 9 维 + `_sym_features` 4 维 → sym(13→8) → head）；输入仍为 label-blind 局域 Pauli 特征。`efficiency_run.py` 新增 `--nonlocal`（默认关，不改既有口径），summary 记 `include_nonlocal`。smoke：`NonlocalQCNN` 2×2/5 epochs 跑通（acc 0.5、1.85s），`efficiency_run --nonlocal --limit-points 1` 跑通（nonlocal_qcnn 205 参、acc 0.5，证据 `results/qcnn8_smoke/`）。未跑正式对比（留给用户烟测）。

- 术语对照（用户 2026-12-24 要求明确）：此前对话里的字母代号已弃用，统一用准确名字——“A”=**等变 QCNN 的可学习非局域组合层**（idea 3，`NonlocalQCNN`，`efficiency_run.py --nonlocal`）；“B”=**混合量子-经典 QNN 框架**（arXiv:2606.28199，`hybrid_qnn.py`）；“A2-小/A3”分别是 2×2 接线烟测与 3×3 烟测。sample-efficiency（idea 4）实验层是 QCNN-5/6 的 `efficiency_run.py` 网格，与 A/B 无关。
- 2026-12-24 QCNN-10 数据接入：`efficiency_run.py` 新增 `--dataset {toric,iso}`（默认 toric 不改旧口径）、`--iso-g`（默认 0.5，|g|）、`--iso-label {sign,magnitude}`；`_build_iso_dataset` 复用 `diagnose_input.build_isoTNS_state`，两组（每对样本同组）：sign = ±|g| vs ∓|g| 二分类（标签只藏在 2×2 块/整行 X 串，1×2 块与单比特无信息），magnitude = 同一符号 g_lo=|g|/10 vs g_hi=min(1,|g|+0.45)（只靠 |g| 难度/局域 |Z| 差异）。cell 增加 `dataset`/`dataset_meta`；summary 增 `dataset/iso_g/iso_label` 与 `input_setting.dataset_note`。smoke（3×3、3/class、1 test group、shots 64、seed 3、5 epochs、--equivariant --nonlocal）：sign 与 magnitude 两模式均跑通，6 学习器全出结果（acc 全 0.5，样本 4/测试 2 仅接线验证）；证据 `results/qcnn10_iso_smoke/`、`results/qcnn10_iso_smoke_mag/`；`qcnn10_iso_smoke2` 验证带反斜杠的 `--output-dir` 正常落到 QCNN/results。注意：magnitude 的 g_lo/g_hi 对 |g|=0.5 为 0.05 vs 0.95；两个类同符号、非同一态，需在解读时说明。
- 2026-12-24 用户复跑 `diagnose_input.py --lx 3 --ly 3 --seed 17 --output-dir results\qcnn10_diag`（15.58s，证据 `results/qcnn10_diag/qcnn10_input_diag_3x3_s17_20261224_161826.json`），与本地一致：A/B 全部 0；C g 扫描单点 |Z| 0.028/0.270/0.684/0.859/0.883（g=0.9/0.5/0.2/0.05/0.01），X 行串 [0, 0.999/0.954/0.824/0.720/0.690]；sign 对 g=0.9/0.5/0.2/0.05 X 行串差 0.734/0.554/0.205/0.038，重叠 0.214/0.037/0.727/0.983，Z 概率恒同，1×2 块 RDM 恒 0、2×2 块差 0.0168/0.0209/0.0125/0.0028。结论：isoTNS 路径的“连续难度旋钮（|g|）”与“符号相位二分类（g>0 vs g<0，差异只出现在 2×2 块与整行 X 串）”均经用户端复现。
- 2026-12-24 用户确认：Zenodo 仓库只是论文样例代码（ED 父哈密顿量 + MC），既不完整也不可直接当数据用；我们自己的物理任务（TC 逻辑扇区）与 2606.28199（表面码 SET+e anyon 的 hybrid QNN）也不同，不能拿对方数据。当前结论：用论文 W(g) 的 plumbing 构造自建 isoTNS 状态作为候选数据源（QCNN-10 下一步：把 iso 分支接进 `efficiency_run.py` 或新数据模块）。
- 2026-12-24 QCNN-10 输入替换诊断（新增 `diagnose_input.py`，只读式诊断、不训练学习器；未改 `efficiency_run.py` 口径）：A 公共噪声（现 `build_dataset` `noise=0/0.2`）下 1x2 块 RDM 差=0、Z串=0、单点 Z 期望=0；B 独立噪声（扇区各自独立随机局部 Pauli，p_err=0.05/0.2）1x2 块 RDM 仍 0（单个随机实例噪声未打破块均匀性）；C isoTNS 路径（按论文 4×4 W(g) 矩阵在 3×3 PBC 上直接求和、投影 h/v 回路宇称）成功构出 256 支撑态：g=1 与 TC 等价；**|g| 减小 → 单点 |<Z_q>| 从 0 升到 ~0.88、X 行串从 0 升到 ~0.69；Z_h(行0) 恒 1、其余行|Z_h|从 0 升到 ~0.5**，即 g 确实提供“连续难度旋钮”，理想 TC 的“全 0”在 g≠±1 的 isoTNS 上不再成立。**g>0 vs g<0 两个 SET 支**：Z 基概率完全相同（同 `|<p|m>|` 随 |g| 变：0.9→0.21、0.5→0.037、0.2→0.73、0.05→0.98、0.01→0.999），X 侧差异只在 **2x2 块（4 个边以上）及行 X 串**（g=0.5: X串 0.954 vs 0.400；g=0.9: 0.999 vs 0.265）；1x2 块 RDM 仍 0。→ 符号标签“局域不可分、需 8 比特块/行串”，正好是 QCNN 的“非局域”任务；|g| 作连续标签则是“中间难度”。smoke 输出 `results/qcnn10_diag_smoke/` 与 `results/qcnn10_diag/qcnn10_input_diag_3x3_s17_20261224_154905.json`。
- 2026-12-24 Zenodo 仓库探查（只读，未改代码）：doi:10.5281/zenodo.10525309 并非完整库，仅 2 个脚本：`ed_2x4.py`（5.9KB，4×2=16 qubit PBC 精确对角化父哈密顿量：P1/P2 投影、A_list 顶点星、Bindex_list 弦、E=B T B T⁻¹、sechE(E−B) 求和 → eigsh 取低能谱；无采样/态制备）与 `particle_walk.py`（2.9KB，1D 粒子世界线 MC 规则）。论文的反向表面码电路/TN 变分（ShHsLin/auto-isoTNS）与 isoTNS 实现不在该记录里（GitHub 搜到的 auto-isoTNS = Zaletel-Pollmann 变分 isoTNS，非本文的 plumbing 构造）。注意：`ed_2x4.py` 的 `P1_build` 只在 4 位全相等时给 √2/√(1+|g|)，且 `g` 用 `P2_build=√(g+0j)`（g<0 取复相位）——父哈密顿量是唯一可拿的现成物，态制备仍需按论文 Eq. 构造 W(g) 或 4-qubit 顶点门。旧记录“Zenodo 有代码”已修正。
- 2026-12-24 文献检索/阅读（用户推荐，未跑算例）：arXiv:2312.05079（Liu, Shtengel, Pollmann，PRR 6, 043256 (2024)）“Simulating 2D topological quantum phase transitions on a digital quantum computer”。与数据生成相关的要点：① 边自旋（link qubits）方格，isoTNS 构造，D=2、张量 `W(g)` 4×4、行归一化约束 `∑|W|²=1`，别名 isometric Tensor Network；② 单参数 g∈[−1,1] 路径连接 g=1 的 standard toric code 与 g<0 的 `ℤ₂^T`-enriched SET 相（反幺正对称 `(∏X_i)K`），相变点在 g=0（退化为经典六顶角无能隙点，转移谱同 XXX 链，能隙 O(1/L²)）；③ 两端点由有限深度局域电路等价，**局域序参量无法区分**，区分靠非局域“膜序” `ℳ`（`|⟨ψ|∏_{i∈P_e} X_i|ψ⟩|^{1/L}`，g<0 为 0、g>0 非零）或边界弦上角（文献 arXiv:2103.04536）；② 参数化 4-qubit 顶点门电路（A(g)/B(g) 单比特+2 CNOT+受控旋转+g<0 加 CCZ），沿对角线顺序并行，线性深度 O(L)（无后选择）；④ 采样：顺序测量协议（本征基随机测量可省比特，对易），经典用 MC 2×10⁶/1.5×10⁶ 轨迹；⑤ 父子哈密顿量 ℤ₂^T 对称、无挫折，g±1 能隙 2；⑥ 论文**无 ML 实验**，仅展望：该可控相变态族可作高维（2D）量子相识别算法（引 Huang 2022、Liu 2023 QCNN）的 benchmark。数据/代码 Zenodo doi:10.5281/zenodo.10525309（开放边界；周期边界无显式 isoTNS 收缩）。
- 与我们数据的关系：它正好补上我们缺的“中间难度数据生成模块”——同 ℤ₂ 拓扑序、可调 g 的相变路径，g→0 时关联长度发散，局域 Pauli 期望/两点关联随 g 变化（≠0），存在真实标签区分（e anyon 分数化 / 膜序）；比“ideal 逻辑扇区 + 公共局域噪声”更适合做等变与 sample-efficiency 的输入替换；但实现需要 isoTNS 顶点张量与 4-qubit 门序列（参考 Zenodo），且论文本身无 ML/网络对比，属于要自己搭实验的“借鉴数据生成”。下一步候选：以 `W(g)` 构造 3×3/4×4 的 isoTNS 态（g 作连续标签，或 g>0 vs g<0 二分），先诊断局域/块 string 期望可分性。
- 2026-12-24 输入替换排查（只读，未改代码）：在 ideal 3×3 逻辑态上实测——1 比特 RDM、任意 2 比特 RDM（153 对）、1×1/1×2/2×1/2×2 顶点块 RDM（2/4/4/8 比特）两类 diff 均为 0（noise=0.2 下因公共局域噪声也恒为 0）；所有 3 比特子集里**只有水平非收缩环** `{0,2,4}`/`{6,8,10}`/`{12,14,16}` 的 RDM diff=0.25（即 Z_h 本身），竖直环 diff=0。结论：TC 不动点处没有任何“非局域但更便宜”的可测特征——要么局域（无信息），要么整环（一步给答案）。可行的输入替换：(1) 加噪声/外场让环长 L 的 Wilson 环期望随 L 衰减、局域 Pauli 期望不再为 0（信息只在大 L 环上），此时 1×2/2×2 子区域 string 真正有用；(2) 把统计量从期望换成方差/二阶矩（P|ψ> 的 ≠±1 涨落）——对理想态无效（方差=0）但对外场态有效；(3) 换任务（横场 TC 相变、不同 N/噪声作为标签），或把可训练测基变换（hybrid QNN）当作“输入重编码”。“扩大训练”无效：输入为 0 时 CV 列全 0、梯度为 0。
- 2026-12-24 概念澄清（用户问）：等变负结果不等于“状态太对称导致等变没用”——根因是去极化/有限 shots 下标签信息只存在于高阶（环级）关联，单比特 Pauli 是 1-body 边际，期望恒 0 且方差与标签无关，任何逐比特等变/组合架构都无信号可学；等变权重共享+循环池化真正对应的是“环上位置平移不变”，这在逻辑态上成立，但只减少假设空间、不创造信息。sample-efficiency 同理：local 臂无信息、nonlocal/both 臂 4 样本饱和，缺的是“信息存在但需少 shots/多比特测量才能提取”的中间难度数据（如 1×2、2×2 子区域 Pauli 字符串期望）；扩大训练样本或加 shots 只会把 0 放大成 0，不能解决。用户提出想补跑有噪声+有限 shots 的 local 臂正式对照（待定/未跑）。
- 2026-12-24 用户实跑 QCNN-8 A 路径烟测（两档，均 `--feature-arm local`、`--nonlocal`）：
  - A2-小（2×2、3/class、1 test group、Gtr 1/2、shots 64、seeds 3/7、10 epochs，6.26s，证据 `results/qcnn8_smoke2/qcnn5_efficiency_2x2_s17_20261224_102754.json`）：`nonlocal_qcnn` 205 参；4 cell 的 accuracy 为 0.0/1.0/0.5/0.5（均值 Gtr1 0.5±0.5、Gtr2 0.5±0.0），null 0.5/0.0/0.5/1.0；同档 classic_cnn 全 0.5、qcnn_pooling 全 0.5、量子核 1.0；n_test_samples=2，粒度 0.5，**仅接线验证**。
  - A3 烟测（3×3、8/class、3 test groups、Gtr 2、shots 256、seeds 17/29/41、60 epochs，31.23s，证据 `results/qcnn8_smoke3/qcnn5_efficiency_3x3_s17_20261224_102856.json`）：`nonlocal_qcnn` 205 参、train_time 0.162±0.006s；三 seed accuracy 0.667/0.5/0.333 → 均值 0.50±0.136，null 0.5/0.5/0.5（均值 0.5±0.0）；同档 classic_cnn 1.0/0.667/0.5（均值 0.722±0.208）、qcnn_pooling 0.5/0.333/0.333（均值 0.389±0.079）、量子核 全 0.5、ridge 0.5±0.0。
  - 判读：`NonlocalQCNN` 与普通 QCNN 均落在随机水平（三 seed 平均 0.50 vs 0.39，单点 6 测试样本差 1–2 个样本即覆盖该差距，无显著提升），与 QCNN-7 结论一致——但注意 seed17 的 classic_cnn=1.0、seed29 的 cnn=0.667 属随机波动，不能报告为“CNN 更好”；null==0.5 说明三 seed 下未出现标签置换仍满分的退化。QCNN-8 在无噪声纯局域 Pauli 输入下确认不可行，下一步应改输入口径（含 1×2/2×2 多比特子区域 Pauli 字符串期望等非局域可测特征）或换任务，而非继续堆网络结构。

## 2026-12-25 QCNN-10 iso 两条烟测结果解读（sign / magnitude）与正式档前的问题

- 用户实跑证据：`results/qcnn10_iso_sign/qcnn5_efficiency_3x3_s17_20261225_101234.json`（59.5s）、`results/qcnn10_iso_mag/qcnn5_efficiency_3x3_s17_20261225_101353.json`（44.2s）；两组都是 3×3、6/class、test 2 组、Gtr 2/4、shots 256、seeds 17/29/41、60 epochs、`--equivariant --nonlocal`。
- sign（|g|=0.5，local 臂）：全部学习器 ≈0.5（Gtr2: ridge 0.42、cnn 0.50、qcnn 0.58、kernel 0.50、equiv 0.42、nonlocal 0.33；Gtr4: 0.42/0.42/0.58/0.50/0.50/0.58），与 null 同量级（测试仅 4 样本，粒度 0.25）。
  - 根因已证：isoTNS 的 g=±0.5 两态**单比特 Pauli 期望严格相同**（实测 max|diff|=0.0），local 臂下按构造不可分，跑多大网格都只会得到 0.5 的 null 表。
  - sign 信息只出现在 X 行串：`<X_{row1}>` pos 0.954 vs neg 0.400（|g|=0.5，差 0.554）；|g|=0.2: 0.824 vs 0.619（差 0.205）；|g|=0.05: 0.720 vs 0.683（差 0.0375）。现有 `--feature-arm nonlocal` 的 logical-Z 环对 iso 态恒为 1.0（两类同值），也不能用。→ sign 要跑必须先加 X 行串特征臂（或重新采用）。
- magnitude（默认 --iso-g 0.5 → g_lo=0.05, g_hi=0.95）：全部学习器 1.0（Gtr2 与 Gtr4 都是；kernel 0.50→0.83）。原因：|ΔZ|max=0.845 / mean 0.195，256 shots 噪声 σ≈0.0625，SNR≈13.5σ，2 个训练组（4 样本）就够了 → 天花板效应，没有样本效率梯度。
  - 难度标定（真实 shot 采样 + ridge 快校，6 组/类、4 训练组、2 测试组、3 seeds）：(0.30,0.35) 0.67@256 / 1.00@1024；(0.35,0.40) 0.75@256；(0.45,0.50) 0.67@256；(0.20,0.25) 0.75@256；(0.40,0.45) 0.83@256；(0.30,0.40) 0.83@256；1024 shots 全部 1.00。→ 想有中间难度需窄窗口 g_hi=g+0.05 左右，且梯度主要在 256 shots 端。
- 另一个结构性问题：iso 模式下每组都是同一对纯态（shot 实现不同），组间无态差异 → `--n-train-groups` 轴与 shots 轴退化（2 组→4 组只是总 shot 翻倍）。正式档前要么加 per-pair g 抖动（每组 g_lo/g_hi 在窗口内随机），要么明确把它解释成“重复测量”轴。
- 建议正式档前最小改动：① magnitude 加 `--iso-window`（g_hi=g+window）；② 可选 `--iso-jitter`（per-pair g 抖动）；③ sign 加 X 行串特征臂（如 `--feature-arm xrow`）。未改代码，等用户确认。

### 2026-12-25 QCNN-10 正式档前改动（已实现，smoke 验证通过）

- 用户 2026-12-25 批准三条改动（`--iso-window`、`--iso-jitter`、X 行串特征臂）。
- 改动 1：`diagnose_input.py` 新增 `xrow_shots(states, lx, ly, n_shots, seed)`（已实现并验证）：按 `build_isoTNS_state` 的边布局（H 边 = x + lx*y，**不是** toric_sector.edge_h 的交错布局）把每行 X 串 `<∏X_{hed}>` 作为有限 shot 均值估计返回 `(n_samples, ly)`；行 0 受 h-loop 约束恒 ≈0。用于给 `efficiency_run.py` 的 `--feature-arm xrow` 提供 sign 标签载体。
- 改动 2（已实现并 smoke 验证）：`efficiency_run.py` —— (a) `_build_iso_dataset` 增 `iso_window`（None 时保持旧默认 g_lo=mag/10, g_hi=min(1,mag+0.45)；给定则 g_lo=mag, g_hi=mag+window 且不 clamp，要求 0<g_lo<g_hi）与 `iso_jitter`（≥0；>0 时每对样本 g 独立乘 (1+U(-j,j)) 并重建态，magnitude 有 100 次重抽避免 a≥b，jitter=0 时每对同态）；meta 改为含 `pairs` 列表与 `iso_jitter`/`iso_window`。(b) `_evaluate_cell`/`run()` 透传两参数；`--feature-arm` 增 `xrow`：调 `xrow_shots` 把第 y 行 X 串均值写进该行 lx 个水平边 q 的 X 槽 `3*q`（iso 布局 q=x+lx*y），其余列 0，形状仍 `(n,3*nq)` 兼容 CNN/QCNN/等变/非局域学习器；summary 增 `iso_window/iso_jitter`，`input_setting` 增 xrow 描述并改写 `feature_arm_note` 为“nonlocal/both 与 xrow 都是补充的非局域诊断、非公平优势声明”，`dataset_note` 说明 sign 单比特严格盲需用 xrow。
- **已验证（组件级）**：`xrow_shots` 在 |g|=0.5 时输出 pos 行串 [0.017,0.963,0.964]、neg [−0.010,0.405,0.419]（2000 shots），与精确期望 0.954/0.400 一致。jitter 与 window 校验正常（window=0 抛 ValueError；jitter=0.05 时每对 g 不同、相邻对 overlap 0.9998）。默认 toric 口径回归 smoke 通过（`results/qcnn10_regression_smoke/`）。
- **首轮 smoke 暴露并修复的标签 bug（重要）**：原 `_build_iso_dataset` 的 sign 分支对**每一对**样本用一次硬币决定 label 0 绑哪个态，导致同一标签 0 一半是 g>0 一半是 g<0，标签映射本身随机、不可学（首轮 xrow smoke ridge 0.38、各网络 0.5–0.62 全在 null 内，证据 `results/qcnn10_iso_smoke_xrow/qcnn5_efficiency_3x3_s17_20261225_154337.json`）。修复：改成全局一次定向 `label0_is_pos`，整份数据集固定 label 0 = 同一个符号支，并在 meta 记 `label0_sector`。注：magnitude 分支本来就是固定 `label 0 = g_lo`（不受影响）。
- **修复后验证**：sign + `xrow` 臂 smoke（|g|=0.5、8/class、test 3 组、Gtr 2/4、shots 64/256、3 seeds、30 epochs，101.3s，证据 `results/qcnn10_iso_smoke_xrow2/qcnn5_efficiency_3x3_s17_20261225_154658.json`）：ridge 0.94/0.94/1.00/1.00、classic_cnn 1.00/1.00/0.94/1.00、qcnn 1.00/1.00/0.94/0.94、equiv 与 nonlocal 全 1.00；null 0.44–0.83；quantum_kernel 恒 0.50（全基直方图稀疏，X 行串信息它读不出）。结论：**sign 的标签信息已在特征里、学习器能学到**；但 |g|=0.5 太易（天花板），正式档需用更小的 |g|（0.2/0.1/0.05）做难度梯度。`xrow` 属非局域算符臂，只作机制诊断，不作“CNN/QCNN 优势”声明。
- 用户端正式运行前仍需注意：三次 `--dataset iso` 的正式跑是用户执行；本助手只做本地最小 smoke 与 ridge 标定。
- **正式档难度标定（真实 shot 采样 + ridge，3 seeds 17/29/41，16 组/类，test 4 组=8 测试样本，输出 `results/qcnn10_calib_formal2.txt`；键为 `shots|train_groups`）**：
  - sign + `xrow`（jitter 0）：|g|=0.2 → 16 shots: 0.54/0.62/0.67、64: 0.88/0.92/0.88、256: 1.00（tr 2/4/8）；|g|=0.1 → 16: ~0.5、64: 0.75/0.54/0.75、256: 0.71/1.00/1.00；|g|=0.05 → 16/64 全 ~0.5、256: 0.75/0.75/0.92。→ **存在清晰难度阶梯**：小 |g| + 小 shots 难、增大 shots 后随训练组数上升。
  - sign 加 `--iso-jitter`（如对 |g| 抖动 ±10%）只改变幅度、不改变符号标签，且能让每组态不同（消除“组=同态重复”导致的 train_groups 与 shots 轴退化）；抖动后数值会略偏离上表（标定在 jitter=0 下做的）。
  - magnitude + local + 窄窗 + jitter 0.05（(0.3,0.05)、(0.3,0.08)、(0.2,0.05)）：准确率普遍卡在 0.5–0.79 且随训练组数不单调（8 测试样本噪声大），说明 jitter 把窄窗拉开了重叠。→ magnitude 只作次要探索档，不作为主结论。
  - 结论：正式档主推 **sign + `xrow` 三档（|g|=0.2 / 0.1 / 0.05，配对应 shots 窗）** + **sign + local 的负对照**（验证 local 特征臂下永远 0.5）+ **magnitude 窄窗探索**（次要）。

- **2026-12-25 正式前烟测（用户实跑）**：`--dataset iso --iso-label sign --iso-g 0.1 --feature-arm xrow --iso-jitter 0.1 --lx 3 --ly 3 --n-samples-per-class 8 --n-test-groups 2 --n-train-groups 2,4 --shots-grid 64 --seeds 17,29 --epochs 30 --equivariant --nonlocal`，147.1s，证据 `results/qcnn10_smoke_before_formal/`。
  - Gtr=2 (64 shots, 2 seeds): ridge 0.625±0.125, classic_cnn 0.625, qcnn 0.5, kernel 0.5, equiv 0.5, nonlocal 0.75±0；Gtr=4: ridge 0.5, cnn 0.625, qcnn 0.75, kernel 0.5, equiv 0.625, nonlocal 0.625。测试仅 4 样本（步长 0.25）、2 seeds，全部落在 0.5–0.75、与 null（0.5–0.75）重叠 → 只能确认接线正常、方向一致（与标定 ridge 0.75/0.54 相符），不能下结论。
  - 本机 60 epochs 单 cell 实测耗时（16/class、test 4、Gtr=8、seed 17、jitter 0.1、xrow、equiv+nonlocal）：shots=256 → 28.3s（ridge 0.875、CNN/QCNN/等变/非局域 0.875、kernel 0.5）；shots=1024 → 22.3s（同精度 0.875）；证据为本次内联 bench（未落盘）。
  - 正式档时间修正：36 cells/条 × ~25s ≈ **15 分钟/条**（此前“5–6 分钟”低估）；4 条约 1 小时。判定：可执行，主戏是 g=0.1 档（64→256 过渡带），g=0.2 预计偏易饱和、g=0.05 预计多数点 ≈0.5。

### 2026-12-25 QCNN-10 正式档第一条：sign |g|=0.2 xrow（用户实跑）

- 命令：`--dataset iso --iso-label sign --iso-g 0.2 --feature-arm xrow --iso-jitter 0.1 --lx 3 --ly 3 --n-samples-per-class 16 --n-test-groups 4 --n-train-groups 2,4,8 --shots-grid 16,64,256 --seeds 17,29,41,59 --epochs 60 --equivariant --nonlocal`；输出 `results/qcnn10_formal_sign_g02_xrow/qcnn5_efficiency_3x3_s17_20261225_171912.json`（132 KB，36 cells，**elapsed 3978.5s ≈ 66 分钟**，远高于“15 分钟/条”的估计）。
- 耗时拆分：`train_time_sec` 合计 1176s，其余 2800s 为非训练开销 —— 含 null 重训（每次重训不比主训便宜）、每 cell 重建数据集（实测 `_build_iso_dataset` 6.5s）+ `xrow_shots`（3 档 shots 共 33s）。**注意**：数据集只依赖 seed（不依赖 Gtr/shots），36 cells 里重复构建了 36 次，缓存可省约半小时/条（未改动，待用户确认）。
- 主结果（4 seeds 均值，测试 8 样本 → 单格步长 0.125）：
  | Gtr \ shots | 16 | 64 | 256 |
  |---|---|---|---|
  | ridge | 0.59 / 0.56 / 0.50 | 0.72 / 0.84 / 0.88 | 0.75 / 0.97 / 1.00 |
  | classic_cnn | 0.66 / 0.50 / 0.59 | 0.88 / 0.84 / 0.84 | 0.88 / 0.97 / 1.00 |
  | qcnn_pooling | 0.75 / 0.75 / 0.66 | 0.72 / 0.88 / 0.91 | 1.00 / 1.00 / 1.00 |
  | equivariant_qcnn | 0.56 / 0.59 / 0.63 | 0.84 / 0.75 / 0.91 | 1.00 / 1.00 / 1.00 |
  | nonlocal_qcnn | 0.69 / 0.56 / 0.56 | 0.78 / 0.78 / 0.88 | 0.97 / 1.00 / 1.00 |
  | supervised_quantum_kernel | 恒 0.50 | 恒 0.50 | 恒 0.50 |
  | null（各格） | 0.38–0.59 | 0.41–0.59 | 0.22–0.59 |
- 解读：**shots 轴有清晰、单调的样本效率斜坡**（16→64→256，全部学习器 0.5–0.75 → 0.72–0.91 → 0.88–1.0；null 稳定 0.4–0.6，64 shots 起学习器与 null 分离）。**Gtr 轴基本平**（16 shots 处 qcnn 0.75/0.75/0.66 无上升；64 shots 处 qcnn 0.72→0.88→0.91 有上升但 std 0.10–0.15，在噪声内）。物理解释：|g|=0.2 是**测量受限**任务（瓶颈是单样本 shot 噪声 ∈ 特征），增加训练组数（jitter ±10%，态分布几乎相同）对准确率增益远小于增加 shots。
- 架构对照：64/256 shots 区间内 classic_cnn / qcnn_pooling / equivariant / nonlocal 彼此相差均在 1σ 内，**没有稳定排序**；256 shots 全部饱和 1.0。结论：|g|=0.2 档不构成“量子架构优势”的证据，只证“信息在特征里、学习器随 shots 单调提升”。
- xrow 臂注意点：`xrow` 是非局域算符臂（行 X 串本身即标签载体），只作机制诊断，不作 CNN/QCNN 公平优势声明；kernel 恒 0.50 属预期（全基直方图 2^18 bin 稀疏）。
- 下一步：同网格跑 |g|=0.1（主档，预期 64 shots 未饱和、更有梯度）；local 臂负对照（预期恒 ≈0.5）。

### 2026-12-25 QCNN-10 正式档第二条：sign |g|=0.1 xrow（用户实跑）

- 命令同上仅 `--iso-g 0.1`，输出 `results/qcnn10_formal_sign_g01_xrow/qcnn5_efficiency_3x3_s17_20261225_215938.json`（36 cells，**elapsed 3826.1s ≈ 64 分钟**，与 g=0.2 同量级）。
- 主结果（4 seeds 均值，测试 8 样本 → 单格步长 0.125；每格依次为 Gtr=2/4/8）：
  | Gtr \ shots | 16 | 64 | 256 |
  |---|---|---|---|
  | ridge | 0.53 / 0.56 / 0.56 | 0.62 / 0.78 / 0.72 | 0.75 / 0.81 / 0.84 |
  | classic_cnn | 0.41 / 0.50 / 0.62 | 0.84 / 0.75 / 0.81 | 0.88 / 0.88 / 0.78 |
  | qcnn_pooling | 0.50 / 0.59 / 0.66 | 0.81 / 0.75 / 0.78 | 0.91 / 0.91 / 0.91 |
  | equivariant_qcnn | 0.47 / 0.50 / 0.59 | 0.69 / 0.72 / 0.69 | 0.84 / 0.78 / 0.88 |
  | nonlocal_qcnn | 0.38 / 0.62 / 0.69 | 0.72 / 0.78 / 0.72 | 0.84 / 0.91 / 0.84 |
  | supervised_quantum_kernel | 恒 0.50 | 恒 0.50 | 恒 0.50 |
  | null（各格，范围） | 0.38–0.72 | 0.34–0.69 | 0.31–0.56 |
- 解读：**与 |g|=0.2 同构，只是难度曲线整体右移**。16 shots 仍在机会水平（真实 0.38–0.69，部分格 null 反超真实，纯小样本噪声）；64 shots 真实 0.62–0.84、null 0.34–0.69，弱分离/部分重叠；**256 shots 真实 0.75–0.91、null 0.34–0.56，清楚分离但未饱和**（不同于 g=0.2 的 256 shots 全部 1.0）。
- Gtr 轴仍平（无单调上升）；架构对照仍无排序：64 shots 处线性 ridge 0.62–0.78 与各网络 0.69–0.84 在 1σ 内重叠；256 shots 处 qcnn_pooling 0.91 略高但 std 0.05–0.10、与 classic_cnn 0.78–0.88、ridge 0.75–0.84 差 ≤1σ。
- 结论：|g|=0.1 是更合适的“未饱和判别档”（若要找架构差异，应在 64–256 shots 这一窗口），但两条正式档合起来只支持“信息在特征里、瓶颈是 shot 统计、模型类（线性→CNN→QCNN→核）无稳定差异”；样本分辨率（8 测试样本、4 seeds）本身不足以分辨 <0.1 的差异。
- 建议收尾判断（待用户确认）：`--feature-arm local` 负对照可不跑正式档——sign 两态 local Pauli 特征 max|diff|=0.0 已实测，数学上恒 0.5，跑 64 分钟无信息；g=0.05 也非必要（标定 64 shots≈0.5、256 shots 0.75–0.92，只把曲线再右移）。若继续要架构差异，需改实验条件（增大测试组/seed，或换标签不能线性读出的特征臂），而非再叠难度档。

### 2026-12-26 QCNN-10 收尾对照完成 + fidelity kernel 只读诊断

- 用户确认收尾；产出对照文档 `QCNN10_sign_xrow_收尾对照.md`（两条正式档 g=0.2/g=0.1 的完整表、Gtr 再平均 shots 曲线、5 条结论、kernel 附注、下一步候选）。Gtr 再平均：g=0.2 ridge 0.552/0.812/0.906、qcnn_pooling 0.719/0.833/1.000；g=0.1 ridge 0.552/0.708/0.802、qcnn 0.583/0.781/0.906；null 均值 0.435–0.552。
- 只读诊断（未改代码、未落盘）：用 `learning_baselines.SupervisedQuantumKernel.fit` 的**精确 statevector fidelity 核**（|<ψ_i|ψ_j>|²）在 `_build_iso_dataset` 同 seeds/切分/jitter 0.1 上复测：g=0.2 组内 fidelity 0.998–0.999、组间 0.51–0.54；g=0.1 组内 0.9995–0.9997、组间 0.86–0.87；**SVM 在 Gtr=2/4/8 全部 1.00**（12 次/档：4 seeds × 3 Gtr）。结论：正式档里 `supervised_quantum_kernel` 恒 0.50 是有限 shot 全基直方图 Bhattacharyya 核在 2^18 bin 下的**估计器退化**，不是“量子核无效”；`efficiency_run` 目前只接 histogram 臂（`fit_kernel`），未接 fidelity 臂。
- 解读要点：exact fidelity 核是 oracle（全 2^18 维精确内积）；真实量子实现需 36-qubit swap test + shots；且 jitter ±10% 使组内态近同质（≈0.999），核方法近似“按态相似度最近邻”，这解释了它 4 个训练样本即满分，也解释了 Gtr 轴平坦。
- 下一步建议（用户提议“经典 CNN + 量子 k-means / 量子 kernel 对比”）：方向可行但需三件修正——① kernel 应分 exact fidelity（oracle 参考）与 shot-based swap-test（真正的 sample-efficiency 轴，须接真实 shot 噪声）两版，正式结果须标注 histogram 版 0.5 的归因；② 仓内无量子 k-means 实现（根目录 `QKM.py` 实为 SSH 数据的 KTA/特征诊断，`kernel_ml_utils.py` 是 SVM/KRR 核工具），需新写基于 fidelity/swap-test 距离的 k-means 或 kernel k-means，评价用无监督纯度/ARI 而非测试准确率；③ 现数据（g=0.2/0.1、jitter 0.1）对任何强核工具都饱和 1.0，比较样本效率必须换未饱和区（更小 g、更大 jitter、或 shots 网格压到 4/8/16/32/64），并先加缓存（每条 60 分钟不可持续）。
- 状态：对照文档已写；新对比方案待用户拍板后实施（未写代码）。
- 2026-12-26 收尾对照文档加**叙事修正**（标题下“先读”节 + 表格 kernel 行脚注 † + 结论 1/4/5 改写）：`supervised_quantum_kernel` 恒 0.50 归因为有限 shot 全基直方图 Bhattacharyya 核（2^18 bin）估计器退化、非量子核方法无效；精确 fidelity 核只读复测全 1.00 是 oracle 上界，需 shot-based swap-test 才能进正式对比；本批正式档未接入可用量子核/量子 k-means，故“CNN vs 量子核”对照尚未成立。
- 2026-12-26 回看此前提到过的对比维度并写入文档“下一阶段对比维度清单（待确认）”：D1 精度、D2 训练样本效率、D3 测量 shot 效率（训练/推理分开，推理 shots 对应 2606.28199 的 50→7/52→13 指标）、D4 参数/模型规模（参数量、支持向量数、簇中心数）、D5 训练/推理时间与总成本、D6 seed 方差与标签置换 null、D7 对称性/等变收益（QCNN-7/8 已有负结果）、D8 非局域性/输入公平性约束、D9 噪声/OOD（noise、jitter、g、晶格）、D10 无监督聚类质量（k-means 专属：纯度/ARI/NMI/Hungarian + 经典 k-means 对照）、D11 可解释性/结构可读性（只记录不造分数）、D12 规模扩展（本轮不做，4×4=2^32）。
- 新模块建议（未写代码，待用户确认维度取舍）：`quantum_kernel_tools.py` + `kernel_compare.py`，覆盖 D1–D6/D8/D10、轻量 D7/D9/D11、不做 D12；数据换未饱和区（g≈0.1、jitter 0.3 或 0.5、shots 8/16/32/64、Gtr 2/4/8、测试组 8、seeds 6–8），先加数据集/xrow 缓存。

### 2026-12-26 QCNN-11 对比模块实现（已确认维度、缓存必做；smoke 通过）

- 用户确认：D1–D12 维度清单全部同意；未饱和区按建议（g=0.1、jitter 0.3、shots 8/16/32/64、swap shots 0/64、Gtr 2/4/8、测试组 8、seeds 17/29/41/59）；缓存必做；模块名 `quantum_kernel_tools.py` + `kernel_compare.py` 无异议。
- 新增 `quantum_kernel_tools.py`：`fidelity_kernel_matrix`（|<ψi|ψj>|²，对角 1）；`swap_test_fidelity_matrix(k_exact, n_shots, seed)`（每对 n0~Binomial(n_shots,(1+F)/2)，F_hat=2n0/n_shots-1，clip [0,1]，对角 1）；`fit_kernel_svm`；`signed_accuracy`（score>0）；`kernel_diagnostics`（within/between、effective_rank=(tr K)^2/||K||_F^2、λ/条件数）；`kernel_kmeans`（kernel-space Lloyd，obj=tr K - Σ_c (1/|Cc|)·1cᵀK1c，n_init=10）；`classical_kmeans`；`clustering_metrics`（Hungarian purity/ARI/NMI）；`standardize_nonconstant`。`_self_test()` 通过（`py -3.13 quantum_kernel_tools.py`；Windows 下 sklearn/joblib 会探测物理核，用 `LOKY_MAX_CPU_COUNT=1` 可消警告）。
- 修改 `efficiency_run.py`：新增 `_dataset_cache_key`/`_load_dataset`/`_load_feature_bundle`；`_evaluate_cell` 增 keyword `cache=None`；`run()` 建 run 内 dict 并传入，summary 增 `cache_entries`。key：数据集 `(seed,dataset,iso_g,iso_label,iso_window,iso_jitter,noise)`；特征/核 `(dkey, shots)`，覆盖 pauli、xrow、nonlocal、histogram kernel。验证（3x3 iso 3/class 16 shots xrow）：首次 14.14s、同缓存命中 0.087s、无缓存新算 5.80s；带/不带缓存 cell（去 train_time_sec）逐字段相等。
- 新增 `kernel_compare.py`：QCNN-11 runner，默认即正式网格（g=0.1、jitter 0.3、shots 8/16/32/64、swap 0/64、Gtr 2/4/8、测试组 8、seeds 17/29/41/59、epochs 60、xrow）。监督：feature_ridge、classic_cnn、qcnn_pooling、classical_rbf_svm、classical_knn、histogram_kernel_svm（退化对照）、fidelity_kernel_svm_exact、fidelity_kernel_svm_swap{k}；无监督：classical_kmeans_features、kernel_kmeans_exact、kernel_kmeans_swap{k}（全样本直推，purity/ARI/NMI，无标签置换 null）；cell 含 kernel_diagnostics、timing、resource_ledger；points 按 (Gtr, shots, swap_shots) 聚合 mean/std；`input_setting.dimension_map` 标注 D1–D12→JSON 字段；输出 `qcnn11_compare_*.json` 拒绝覆盖。可选 `--include-equivariant/--include-nonlocal`（D7）。
- 烟测证据：`results/qcnn11_smoke/qcnn11_compare_3x3_s17_20261226_102407.json`（3x3、3/class、1 test、2 cells swap0/32、45.5s）：exact 1.00、swap32 1.00、histogram 0.50、ridge/rbf 1.00（2 训练样本小样本）、cnn/qcnn 0.50；组内 fidelity 0.9986 vs 组间 0.8843；hist 核组内 0.174 vs 组间 0.169（无信息）。`results/qcnn11_smoke_multiseed/qcnn11_compare_3x3_s17_20261226_102541.json`（4 cells、2 seeds、63.2s、n_runs=2、cache 6）。`results/qcnn11_smoke_toric/qcnn11_compare_2x2_s17_20261226_102704.json`（toric/local 路径回归通过）。
- 发现：`pilot_run._accuracy` 的 `scores >= 0.5` 阈值不适用于 SVM `decision_function`（正类阈值是 >0）；历史 `efficiency_run`/`compare_run` 口径不改（当时 histogram 核 scores≈0、全同类预测、均衡测试集下两阈值同为 0.50，收尾结论不变），新模块用 `signed_accuracy`。已写入对照文档叙事修正第 5 条与“实现状态”节。
- 正式指令（已给用户，未跑）：`py -3.13 kernel_compare.py --lx 3 --ly 3 --n-samples-per-class 16 --n-test-groups 8 --n-train-groups 2,4,8 --shots-grid 8,16,32,64 --swap-shots-grid 0,64 --seeds 17,29,41,59 --epochs 60 --dataset iso --iso-label sign --iso-g 0.1 --iso-jitter 0.3 --feature-arm xrow --output-dir results/qcnn11_formal_g01_jitter03`；预计 70–90 分钟（缓存后数据集+特征约 20 分钟，96 cells 训练约 50 分钟）；可先 `--swap-shots-grid 0` 或 `--limit-points 3`。未做 Git 提交。

### 2026-12-26 QCNN-11 正式档实跑（g=0.1, jitter 0.3）

- 文件：`results/qcnn11_formal_g01_jitter03/qcnn11_compare_3x3_s17_20261226_110655.json`（96 cells/24 points，elapsed 1780.6s≈29.7min，cache_entries 36）。
- 主结果（Gtr 平均，4 seeds）：exact fidelity 核 96/96 cell 全 1.000；swap64 48/48 cell 全 1.000（Gtr=2 也满分）；kernel_kmeans exact/swap64 purity=ARI=1.000。xrow 臂：overall ridge 0.602 / cnn 0.596 / qcnn 0.618 / rbf 0.581 / knn 0.581 / hist 0.482，null≈0.50（单格 0.34–0.69）；64 shots 最高 qcnn 0.714±0.07 vs cnn 0.672±0.15、ridge 0.656±0.11，1σ 内无排序；Gtr 轴仍平；16 shots 低谷系噪声。classical_kmeans_features purity 0.54–0.76 / ARI −0.02–0.27。
- 诊断：exact within 0.9968 / between 0.8646 / effrank 1.15；hist within 0.1489 / between 0.1484 / effrank 18.3。jitter 0.3 未降低核 gap（与 jitter 0.1 的 0.86 相当），只削弱了 xrow 信号。
- 标定（seed 17，jitter 0.3）：exact 在 g=0.05/0.02 仍全 1.0；swap 在 g=0.02 有清晰梯度（8≈0.56–0.63，16≈0.63，32≈0.75–0.81，64≈0.75–0.94）；xrow+ridge 在 g=0.02 需 1024–4096 shots 才到 ~0.7。g=0.05 是中间档。
- 结果文档：`QCNN11_compare_g01_jitter03_结果.md`（含主表、聚类、诊断、耗时拆分、D1–D12 覆盖表、下一步建议）。
- 结论：本档不能比较 CNN 与量子核的样本效率；得到的是“核饱和上界 vs xrow 弱信号”的阶段性事实。建议下一档 g=0.02 + swap shots 8/16/32/64 + 特征 shots 64/256（96 cells，30–45min），或就此收叙事。未改代码、未提交 Git。

### 2026-12-26 过渡带/N80 框架落地（待验证）

- 新增 `kernel_compare.py` 的 `_n80_interpolate` + `_compute_n80` 摘要：对每个监督学习器在固定 Gtr 下沿 shot 预算轴（特征臂用 `shots_per_axis_per_sample`，swap 核合并 `swap{k}` 名称用 `swap_test_shots`）对数线性插值到 seed 均值准确率首次 ≥ target（默认 0.8，`--n80-target`）的预算 N80；输出 flag（`interpolated` / `at_or_below_min_grid` / `not_reached` / `not_applicable_statevector_oracle`）、`grid_budget/grid_accuracy`、`n_train_samples`、`budget_unit`、`total_train_measurements`（特征臂 n_train*3*shots；swap 臂 C(n_train,2)*swap_shots）；exact 核无 shot 预算标 N/A。summary 增 `n80` 键，`dimension_map` D2/D3 指向它。
- 计划验证：py_compile + 用 g=0.1 正式档 points 计算 N80 + 合成数据测插值 + 小烟测确认 JSON 含 n80。
- 验证完成（2026-12-26）：`py -3.13 -m py_compile kernel_compare.py` 通过；合成 [8,16] acc [0.6,0.9] → N80=12.70（log 线性，bracket [8,16]），[0.9,0.95]→8.0 at_or_below_min_grid，[0.5,0.7]→None not_reached；用 `results/qcnn11_formal_g01_jitter03/...json` points 直接调 `_compute_n80` 得：xrow 各学习器（ridge/CNN/QCNN/rbf/knn/hist）全部 not_reached（64 shots 最高 qcnn ~0.71），exact→not_applicable_statevector_oracle，swap 合并 family→64.0 at_or_below_min_grid；端到端烟测 `results/qcnn11_smoke_n80/qcnn11_compare_2x2_s17_20261226_151956.json`（4 points/7.5s，swap-grid 0,8）JSON 含 `n80`，swap8 正确合并为 `fidelity_kernel_svm_swap` 单一 family。
- 物理前提纠错：`--feature-arm xblk`（2×2 块 X 边际）**未实现**：真 2×2 顶点块的 8 边 X 基边际在 g=±0.1 均为严格均匀 1/256（L1 偏差 5e-15），块内 255 个非空子集 X 期望全为 0；sign 只存在于非可缩整行/整列 X 串（g=0.1 行 [0, 0.757, 0.757]，g=-0.1 行 [0, 0.672, 0.672]；行/列 0 为 0）。此前 diagnose_input 的 `X_marginal_L1_2x2=0.0851` 是布局错配：`region_sites` 用交错 edge_h/edge_v 取到索引 {0,1,2,3,6,7,8,9}，在 isoTNS 布局下包含整行 y=2（6,7,8）。故此数据源上“标签线性不可读的 X 特征臂”无法靠换 2×2 块实现，需改数据源（噪声/缺陷/开边界等）。

- 2026-12-28 QCNN-11 第三条正式档 g=0.02 jitter 0.3 xrow（results/qcnn11_formal_g002_jitter03/qcnn11_compare_3x3_s17_20261228_154633.json，96 cells，elapsed 4017.7s≈67min，cache_entries 20）。配置 shots 64/256 × swap 8/16/32/64 × Gtr 2/4/8，seeds 17/29/41/59。结果：swap 核首次出现单调过渡带——swap8/16/32/64 均值 0.573/0.583/0.667/0.734（null 0.52-0.56），Gtr8 64 shots=0.81，n80=59.1 pair-shots（interpolated），Gtr2/4 not_reached；exact 全 96 cells 1.000；histogram 无信息；xrow 特征端全部死区（ridge 0.544、cnn 0.534、qcnn 0.523、rbf 0.539、knn 0.536 vs null≈0.48，seed-std 0.07-0.12），即 64/256 shots 特征端仍不可学（标定需 1024-4096）。聚类：kernel_kmeans_swap64 pur 0.90/ARI 0.73，exact 1.00，classical kmeans xrow pur 0.56/ARI -0.01。诊断 exact within 0.9999/between 0.9947 effrank 1.01；swap8 within 1.000/between 0.995。耗时：qcnn 921s+cnn 914s 为主，特征 281.8s。公平性：swap 64 shots 每对 64 次 → C(16,2)×59≈7080 总测量 vs xrow Gtr8 64 shots 3072 次。结论：过渡带只在 swap 侧打开，xrow 侧仍缺；建议要么补 shots 1024,4096 的 xrow 档（swap grid 0），要么收尾。结果文档 QCNN11_compare_g002_jitter03_结果.md 已写。未提交 Git。

- 2026-12-28 标定（seed 17/29/41/59，g=0.02，jitter 0.3，xrow，ridge，256/1024/4096 shots，Gtr2/4/8）：256 shots 均值 ≈0.51（仍死区）；1024 shots ≈0.60；4096 shots ≈0.76（seed29 Gtr8 0.875、seed41 0.875、seed59 Gtr8 0.812，seed17 较低 0.688–0.75）。seed 间波动大（单 seed 0.31–0.875），故正式档必需 4 seeds；4096 需 ~0.75 才起跳，与 swap 64 的 0.73 对照点形成交叉候选。下一步指令：kernel_compare --shots-grid 256,1024,4096 --swap-shots-grid 0（只跑特征端，12 points×4 seeds=48 cells，约 25 min）。

- 2026-12-28 补跑 xrow_hi 档（results/qcnn11_formal_g002_jitter03_xrow_hi/qcnn11_compare_3x3_s17_20261228_224322.json，36 cells，2720.5s≈45min，shots 256/1024/4096 × swap=0 × Gtr 2/4/8 × 4 seeds）。xrow 特征端：64/256/1024 全死区（0.45-0.59 vs null≈0.49）；4096 首次起跳：ridge 0.714/cnn 0.724/qcnn 0.724/rbf 0.760/knn 0.745（Gtr2/4/8 均值；Gtr8 0.81/0.84/0.80/0.77/0.77），null≈0.51。N80(Gtr8)：ridge 3761 shots（≈180k 测量）、classic_cnn 3373（≈162k）；qcnn 0.7969/rbf 0.7656/knn 0.7656 未达。与 swap 侧（64 pair-shots Gtr8=0.81，N80=59.1 pair-shots≈7.1k 测量）合并：两条升华带在 ≈0.73-0.81 处并排，等精度下 swap 总测量约为 xrow 的 1/25。cs 聚类：classical kmeans(xrow) 4096: pur 0.77/ARI 0.29；swap64 核 0.90/0.73。文档 QCNN11_compare_g002_jitter03_交叉对照_总表.md 已写。结论：第一条“量子核更省测量”的定量证据（测量数层面，限于本臂/仅计测量次数）。未改代码、未提交 Git。

- 2026-12-29 论文 B 独立立项（`Desktop/article/B/`，非 QCNN 代码仓，未提交 Git）：用户采纳“另立论文/附录，不塞进 A”。A 的 claim 表、正文、不许写清单一字未动，仅在 `A_paper_skeleton.md` §VII.5 之后插入可删中文指针 `VII.5a`（不写数字，跨任务不互引）。新建 `B/B_abstract.md`（一页摘要 + 数字表 + 因果链）、`B/B_paper_skeleton.md`（§0–§11 节级骨架，双 claim：claim K 核侧正面 vs claim N 特征端无排序；图表清单；公式 EB1–EB7；摘要草稿中英；不许写清单；fallback；与 A 的接口）、`B/README.md`（导航/命名/数据/待办）；`article/README.md` 新增“已立项（promoted）”节记 `B/`。待办：EB6 取整口径锁“约 1/25”、附录 A `cache_entries` 从 JSON 读、Fig B1/B2（`article/figures/figB*`）、G-B2 可选只跑 4096 shots 等变/非局域。本轮只写文档，未改 QCNN 代码。

- 2026-12-29 D7 补跑（论文 B 待办第 4 条，用户指令“先补充4”）：`py -3.13 kernel_compare.py --lx 3 --ly 3 --n-samples-per-class 16 --n-test-groups 8 --n-train-groups 2,4,8 --shots-grid 4096 --swap-shots-grid 0 --seeds 17,29,41,59 --epochs 60 --dataset iso --iso-label sign --iso-g 0.02 --iso-jitter 0.3 --feature-arm xrow --include-equivariant --include-nonlocal --output-dir results/qcnn11_formal_g002_jitter03_d7`。输出 `results/qcnn11_formal_g002_jitter03_d7/qcnn11_compare_3x3_s17_20261229_121442.json`（12 cells / 3 points，elapsed 350.8s，cache_entries 12；joblib wmic UserWarning 无害）。公共学习器与 xrow_hi@4096 逐位相等。equivariant_qcnn 0.641/0.609/0.641、nonlocal_qcnn 0.672/0.656/0.609（Gtr2/4/8，4-seed 均值，null≈0.47–0.61），参数量 97/205，N80 全 not_reached；低于 qcnn_pooling（0.688/0.688/0.797）与 classic_cnn（0.641/0.688/0.844）。结论：D7（等变/非局域）在 4096-shots xrow 特征端无收益，与 QCNN-7/8 负结果一致，B 的 claim N（特征端无架构排序）不变。已写入 `QCNN11_compare_g002_jitter03_交叉对照_总表.md`（新 §0b + 并排表/结论 3/下一步联动）。未改代码、未提交 Git。

- 2026-12-29 16:38 用户复跑 D7 命令（同参数），落盘 `results/qcnn11_formal_g002_jitter03_d7/qcnn11_compare_3x3_s17_20261229_163859.json`（12 cells，627.6s，cache 12）：与 121442 档全部学习器/聚类逐位相等（确定性复现），保留为证据。开头 joblib `[WinError 2]` wmic 警告再次出现，无害（Windows 11 无 wmic；可 `LOKY_MAX_CPU_COUNT` 消除）。
- 2026-12-29 论文 B 待办 1/2 关闭：EB6 口径锁「约 1/25」（7,095 / 162k–181k = 1/23–1/25；1/23 仅作上界不单报）；cache_entries 从 JSON 实读——`formal_g002_jitter03` 20 / `xrow_hi` 28 / `d7` 12（耗时 4017.7 / 2720.5 / 350.8 s）。已写进 `article/B/B_paper_skeleton.md`（EB6、附录 A、§6 非数据项/顺序）、`article/B/README.md`；D7 重复运行行已补进 `QCNN11_compare_g002_jitter03_交叉对照_总表.md` 与 `B/README.md`。
- 2026-12-29 为 git 上传准备：新建 `QCNN/README.md`（定位/主结果表/复现命令/目录/文档/边界）与 `QCNN/.gitignore`（排除 `__pycache__`、`*.pyc`、`*.png`、`*.pdf`、`.dsh_commit_*.txt`、`*.pid`、`*.err`；保留全部 JSON 证据）；`py_compile` 全部 11 个 .py 通过，`quantum_kernel_tools.py` 自检 OK。

- 2026-12-29 根 README / MEMORY_INDEX 加 QCNN 入口（方案 B，用户同意；article 未动）：`data_creation/README.md` 顶部加一条 QCNN 导读（主结论 + 入口），目录树加 `QCNN/` 行；`MEMORY_INDEX.md` 目录树加 `QCNN/` 行、文件登记表加 `QCNN/README.md` 行。`git add` 仅这 3 个文件（README.md 全新；MEMORY_INDEX.md 语句级补丁，保留工作区原有的他人未提交改动；QCNN/README.md 为已跟踪文件的此前未提交改写）。
- 2026-12-29 QCNN/README.md 口径修正（待验证→已验证）：原主表按"单点"重建的 4-seed 均值（如 qcnn 0.72、ridge 0.71）与主表 §1 的聚合口径（同 shots 档全部 cell 平均，含 Gtr 2/4/8）不等。重算（临时脚本 `qcnn_means.py`，仅读 JSON）：xrow_hi@4096 聚合均值 ridge 0.714 / cnn 0.724 / qcnn 0.724 / rbf 0.760 / knn 0.745（Gtr8 逐点 0.8125 / 0.8438 / 0.7969 / 0.7656 / 0.7656）；d7 聚合 equivariant 0.630 / nonlocal 0.646（Gtr8 0.6406 / 0.6094）。README 表补 rbf/knn 行、D7 改 0.63/0.65、加口径脚注；QCNN11 总表 §1 表 head 与口径一致无需改。py_compile 11 文件仍通过。

- 2026-12-29 审核 issue 清单（用户：不同意把 B 放进清单；优先级先 4 条）：新建 `reviews/QCNN-issues/` —— `ISSUES.md`（总表 + 结构 + 待排期 P2/P3 八条）、`PROMPTS.md`（§0 通用契约 + 4 条可复制 prompt）、`FINDINGS_TEMPLATE.md`、`Q-01_n80_total_train_measurements.md`、`Q-02_n80_boundary_flags.md`、`Q-03_aggregation_convention.md`、`Q-04_architecture_ordering_stat.md`。均为“静态审核、不烟测”口径（只读、禁跑脚本、判据三态、给文件:行号/JSON 路径）。预查硬数据：Q-01 n_train_samples Gtr8=16、C(16,2)*59.1257=7095.088 与 JSON 一致、误用组数会差 4.3 倍；Q-02 qcnn_pooling.8 在 xrow_hi 与 d7 都是 not_reached（0.796875），d7 的 cnn/ridge.8 是 at_or_below_min_grid(n80=4096.0)；Q-03 两种聚合 4096 跨Gtr 0.7135/0.7240/0.7240/0.7604/0.7448 vs 仅Gtr8 0.8125/0.8438/0.7969/0.7656/0.7656；Q-04 ddof=0 std、Gtr8 cnn−qcnn=0.0469(0.50σ)、qcnn−nonlocal=0.1875(1.35σ/2.00σ)、cnn−equiv=0.2031(2.58σ)、nonlocal null≈0.578。未改 article、未 commit。
- QCNN 记忆同步：Q-01…Q-04 见 `reviews/QCNN-issues/`；下一步等用户选是否提交 + 是否展开 P2 八条。四个 md 里提到的行号（kernel_compare.py:430-441 等）均为 2026-12-29 17:11 提交 2c14977 之后的文件状态。

- 2026-12-29 机器学习仓补“静态审核三件套”（照 skyrmion 仓版式；用户提出“需要补充”）：新建 `data_creation/docs/AI_AGENT_PROMPT.md`（英文+中文两段 prompt，范围只审 `QCNN/`，禁止运行 QCNN 下任何脚本/训练/装包，输出 5 段固定格式；引用 `QCNN/reviews/QCNN-issues/` 4 条 P1）、`data_creation/AGENTS.md`（coding agent 规则：默认静态只读、只审 QCNN 子目录、读 AI_AGENT_PROMPT）、`data_creation/.github/ISSUE_TEMPLATE/agent-static-audit.md`（issue 模板 preload 英文 prompt + 人核对清单）。全部为草稿，未 commit。另注：skyrmion-numerical-tools 的 issue 页当前 0 个 issue（open+closed），其 prompt 在其 `docs/AI_AGENT_PROMPT.md` 与 issue 模板；MU 仓此前无同款三件套。

- 2026-12-30 首轮静态审核（同学 Codex，GitHub issue #1）落地 + 本机复核：Codex 的 issue #1 指出 `build_isoTNS_state` 的 ph/pv 投影（`diagnose_input.py:187-199`）与论文附录 F 的 `B_p|ψ⟩=0` 不相容，并附测量预算口径（xrow 只用 X 轴、特征端 ×3）、`_accuracy` 用 `score>=0.5` 判 logit（概率门槛≈0.6225）、Q-02 上界/下界写反、Q-04 的 std 实为 ddof=1、README 复现命令缺 `--iso-g 0.02`。本机 `py -3.13` 只读复算：g=1 支撑 256/262144，支撑对 9 个方格翻转 2304/2304 次出界（未投影支撑 1024、翻转留内 0）；CNN ddof0=0.06988 / ddof1=0.08069。审核包已改写：`QCNN/reviews/QCNN-issues/` 删除旧 `Q-01…Q-04` 四条 md、重写 `ISSUES.md`（首轮结论表 + 待审 R-01…R-04 / Q-05…Q-12）、`PROMPTS.md`（§0 通用契约 + 第二轮 prompt），新增 `findings/findings_issue-1.md`；`FINDINGS_TEMPLATE.md` 与三件套里的旧 Q-01…Q-04 / `findings_Q-xx` 引用改为新名。未改任何实验代码、未改数值、未提交 article/B。
