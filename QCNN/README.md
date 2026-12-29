# QCNN 机制 pilot（QCNN-0 → QCNN-11）

> 测量受限任务上，**量子核（shot-based swap-test 保真度核）**、**有限 shot 特征端**（ridge / 经典 CNN / QCNN / 等变与非局域变体 / RBF-SVM / kNN）与**无监督聚类**的对照。核心是过渡带框架（饱和区 / 死区 / 过渡带）与 N80 预算标量。
> 项目记忆：`memory/INDEX.md` → `memory/progress.md`（每次改动的完整判决史与证据路径）。

## 一句话结果（g=0.02、jitter 0.3、xrow 特征臂、4 seeds、16 测试样本）

| 侧 | 预算 | 精度（4-seed 均值） | N80（Gtr8） | 总训练测量数（Gtr8） |
|---|---|---|---|---|
| swap 核 | 64 pair-shots | 0.73（Gtr8 0.81） | **59.1 pair-shots** | **≈7,095** |
| xrow + classic_cnn | 4096 sample-shots | 0.72（Gtr8 0.84） | **3373 shots** | ≈161,925 |
| xrow + ridge | 4096 sample-shots | 0.71（Gtr8 0.81） | **3761 shots** | ≈180,531 |
| xrow + qcnn_pooling | 4096 sample-shots | 0.72（Gtr8 0.80） | 未达（Gtr8 0.797） | 196,608 @4096 |
| xrow + rbf_svm / knn | 4096 sample-shots | 0.76 / 0.74（Gtr8 0.77 / 0.77） | 未达（Gtr8 0.766） | 196,608 @4096 |
| equivariant / nonlocal QCNN | 4096 sample-shots | 0.63 / 0.65（Gtr8 0.64 / 0.61） | 未达 | 196,608 @4096 |
| exact 保真度核 | statevector oracle | 1.00 | N/A | — |

> 口径：表中“精度”= 对同一预算档下的全部 cell（该档 × Gtr 2/4/8 × 4 seeds）取均值，用于和 N80 判据（同一 `n80` 字段）对齐；只取 Gtr8 的逐点种子均值另在括号内给（例如 classic_cnn@4096/Gtr8 = 0.844、qcnn_pooling = 0.797）。两套数字不要混用。该表的聚合方式同 `QCNN11_compare_g002_jitter03_交叉对照_总表.md` §1。

- 等精度（0.8）下 **swap 核总训练测量数约为特征端的 1/25**（仅测量次数口径，未计 2 份态与 36 比特 SWAP 电路开销）。
- 特征端内部（4096 shots）无架构排序：ridge / CNN / QCNN / RBF / kNN 差 ≤1σ；等变/非局域 QCNN 更低。
- exact 核恒 1.0 是 statevector 上界，直方图核恒 ≈0.5 是估计器退化（2^18 bin），两者都只作对照界。

## 复现（正式档）

```powershell
cd C:\Users\32493\Desktop\data_creation\QCNN
# swap 侧（96 cells，约 67 min）
py -3.13 kernel_compare.py --lx 3 --ly 3 --n-samples-per-class 16 --n-test-groups 8 `
  --n-train-groups 2,4,8 --shots-grid 64,256 --swap-shots-grid 8,16,32,64 `
  --seeds 17,29,41,59 --epochs 60 --dataset iso --iso-label sign --iso-g 0.02 --iso-jitter 0.3 `
  --feature-arm xrow --output-dir results/qcnn11_formal_g002_jitter03
# xrow 侧（36 cells，约 45 min）
py -3.13 kernel_compare.py --shots-grid 256,1024,4096 --swap-shots-grid 0 `
  --output-dir results/qcnn11_formal_g002_jitter03_xrow_hi
# D7 等变/非局域（12 cells，约 6 min）
py -3.13 kernel_compare.py --shots-grid 4096 --swap-shots-grid 0 `
  --include-equivariant --include-nonlocal --output-dir results/qcnn11_formal_g002_jitter03_d7
```

其余参数默认即正式网格（seeds 17/29/41/59、epochs 60、xrow 臂、target 0.8）；`kernel_compare.py --help` 看全部。
若出现 joblib `[WinError 2]` / 找不到 wmic 的 `UserWarning`：Windows 11 已移除 `wmic`，**不影响结果**；可设 `LOKY_MAX_CPU_COUNT=4` 消声。

## 目录

| 路径 | 作用 |
|---|---|
| `toric_sector.py` / `model_registry.py` | 环面稳定子扇区数据与模型注册表（QCNN-0） |
| `pilot_run.py` | 局域 RDM 诊断 runner（QCNN-0/1） |
| `compare_run.py` | 三学习器对比 runner（QCNN-3/4） |
| `learning_baselines.py` | ClassicCNN / QCNNWithPooling / SupervisedQuantumKernel（histogram 版） |
| `equivariant_qcnn.py` | EquivariantQCNN（QCNN-7）/ NonlocalQCNN（QCNN-8） |
| `hybrid_qnn.py` | 混合量子-经典 QNN 框架（QCNN-9，仅框架） |
| `diagnose_input.py` | 输入诊断：isoTNS 态构造、X 行串有限 shot 特征 |
| `efficiency_run.py` | 特征端 sample-efficiency runner（iso 数据、xrow、缓存） |
| `quantum_kernel_tools.py` | 保真度核、swap-test 核、SVM、kernel k-means、聚类指标、核诊断 |
| `kernel_compare.py` | QCNN-11 对比 runner（监督 8 类 + 聚类 3 类 + N80） |
| `results/` | 全部 JSON 证据（正式档 / 烟测 / 标定） |
| `memory/` | 项目记忆索引与判决史 |
| `*.md` | 结论文档（见下） |

## 文档

| 文件 | 内容 |
|---|---|
| `QCNN11_compare_g002_jitter03_交叉对照_总表.md` | **主表**：swap 侧 + xrow 侧 + D7 补点，N80、总测量数、聚类、诊断、耗时、结论 |
| `QCNN11_compare_g002_jitter03_结果.md` | swap 侧单档解读 |
| `QCNN11_compare_g01_jitter03_结果.md` | g=0.1 档（饱和区）解读 |
| `QCNN10_sign_xrow_收尾对照.md` | QCNN-10 收尾、过渡带框架、N80 定义、xblk 物理纠错 |
| `memory/progress.md` | QCNN-0 → QCNN-11 全记录（含改代码/验证/回退） |

## 边界

- 结论限于本任务（isoTNS `W(g)` 3×3 PBC、SET sign、|g|=0.02、jitter 0.3）与本特征臂；xrow 臂是**非局域诊断臂**，不是公平优势声明。
- 1/25 是**测量次数**口径；未计 2 份态、36 比特 SWAP 电路与每对二项采样成本。
- 不做规模扩展（4×4 为 2^32 维态）。
