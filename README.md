# SSH-Hubbard DQAP / QKM 机器学习

> ## 🧭 先读这里（**2026-11-27 最后更新**）
>
> **一页式索引：[`MEMORY_INDEX.md`](MEMORY_INDEX.md)**（第一站；含推荐读法、文件登记表、**六条**硬约束、已撤回结论速查、**大文件登记**、**未解决异常**）
>
> **🆕 2026-12 QCNN 机制 pilot（独立支线，与上面主线无依赖）**：入口 [`QCNN/README.md`](QCNN/README.md) —— 测量受限任务上的**量子核（swap-test 保真度核）vs 有限 shot 特征端**对照：过渡带框架（饱和区/死区/过渡带）、N80 测量预算、聚类。一句话结论：g=0.02 的过渡带里，swap 核达到 0.8 精度约需 **7.1k 次训练测量（N80=59.1 pair-shots）**，xrow 特征端需 **162k–181k 次**（约 **1/25**）；特征端内部架构差 ≤1σ。证据在 `QCNN/results/`，判决史在 `QCNN/memory/progress.md`。
>
> **主文档**：[`主线修正备忘_相分类信息含量审计_20260928.md`](主线修正备忘_相分类信息含量审计_20260928.md) —— 当前 **v31**。
> 读法：**§0**（主线修改）→ **§7 最后一条**（最新变更）→ **§8.5**（已撤回结论清单，**39 条**，引用前的过滤器）→ 再按需跳读。
>
> ### 🆕 2026-11-27：主轴已再次移动 —— 从「迁移率边」到「A 路线」
>
> **先看这三句**：v28–v31（2026-10-12 … 10-18）全是**收口与负结果**，不是新物理；
> 「准周期 + 迁移率边 + ML」这条轴**已经走到头**，ML 在这里没有位置；
> 现在的主轴是 **A 路线**（1D 无公度键调制 → CDW 边界），它**不是 ML 论文**。
>
> **v28–v31 一句话各一条**
>
> * **v28**：Tier-2 Step 0 —— 发现并修掉**上游环（TBC）闭合键 bug**（`ssh_model.py:221` `wn[ncell]` → `wn[ncell−1]`）；
>   `δE_κφ` 判据在本模型**双精度不可分辨**（**不是**"前提不成立"）。
> * **v29**：**C2 判据彻底关闭**（有理 / 无理 α 两条独立路线，根因**有隙**而非精度）；
>   `ptp_κ(λ)` 峰位 = `λ_topo`（尺寸无关）；`λ_c^loc` 改报 **(0.991, 0.995]** ⇒ 扩展窗口比原报**更宽**。
> * **v30**：Tier-1 标签分辨率对照 —— 细网格下 `ε_c` 在 λ∈[0.4,0.85] **低估 27–55%**；
>   `m_ext` 二分类**作废**（260/260 单类）；**判决线一条没翻** ⇒ 双标签定案 `L1=ε_c⁺`(ML) / `L2=Δ_win`(物理)。
> * **v31**：**A 测试**（4 个分段结构标量）—— 6 标量干净二分、无中间态 ⇒ **「换单标量」路线正式关闭**，
>   剩下的只有 Tier-2（`U≠0`）。**⇒ 这条 ML 主轴到此收口，结论是负结果。**
>
> **现在的主轴 = A 路线：无公度键调制看得见哪个 CDW 边界**
>
> * 入口：[`a_route/A_paper_skeleton.md`](a_route/A_paper_skeleton.md)（节级骨架，标 `卡住` 的节不许动笔）、
>   [`a_route/A_gap_table_20261124.md`](a_route/A_gap_table_20261124.md)（缺口表）。
> * **A 是 T2**（具体体系结论，方法不新、增量全在结论）⇒ **不是 ML 论文**，ML 只在讨论里提一句动机。
> * 两条**互相独立**的 claim：spinless（`2K` 穿越 1，L=48/64/80）与 spinful（`amp_s` 跳变，L=32），
>   **各自报告、不做比值**（老 headline 的「15 倍」已作废：两个数用**不同估计器、不同 `L`** 测的，比值测的是管线）。
> * 措辞红线：写 **「λ 的一次项严格为零」**（指 λ 展开的一次项，**不是**相变级数）；
>   移位是 λ² 阶且**通道无关**；`κ` **不可测**（五条独立路线 FAIL）⇒ **不进论文**。
> * 配套判据/笔记：[`dmrg/E0_checklist.md`](dmrg/E0_checklist.md)（可写算符可枚举性）、
>   [`dmrg/bosonization_note.md`](dmrg/bosonization_note.md)、[`dmrg/C_route_candidate_audit.md`](dmrg/C_route_candidate_audit.md)。
> * 新支线：[`SmoQyDQMC/`](SmoQyDQMC/DQMC_记忆_20261127.md) —— DQMC 数据供给试点：
>   pilot → checkpoint → `hst` 三段通了，**但还没证明构型能喂 CNN**。
> * **原始数据不在仓库**：`.jld2` 在服务器 `~/dmrg/`（已被 `.gitignore` 挡掉），入库的只有代码 / 文档 / 小数据。
>
> **★ 2026-10 的主轴（已被上面的 A 路线取代，保留作历史）**：由「静态 SSH-Hubbard（标签 ≡ `sign(t2−t1)`）」改为
> **「准周期（Aubry–André）hopping 调制 + 迁移率边」**，标签取**「局域/扩展」而非「拓扑」**
> （拓扑边界是闭式几何平均 `v = w(1+√(1−λ²))/2` ⇒ 仍解析可约；只有迁移率边无闭式）。
>
> ### 🆕 2026-10-09 **v27：α 判决反转 + Tier-1 数字的环境摆幅**（**修正 v26 的两处**）
>
> * ✅ **`α` 依赖成立但弱**（**反转 v26 的"不成立"**）：v26 是拿 `--quick` **冒烟跑**的加密结果当判决，
>   且只加密了**单个 λ**。重做（**每个**候选 λ × 5 个无理 α × 4 级网格 `nE=121/242/484/968`）后，
>   `0.7549` 与 `1/π`（λ=0.60）、`√2−1` 与 `0.7549`（λ=0.75）**在全部 4 级网格上符号一致**，
>   最细网格极差 **19–35 dE** ⇒ `ε_c` **不是** `(v,w,λ)` 的函数 ⇒ **主标签成立**。
>   ⚠️ 但相对 λ 依赖它是**弱**的，且**单个 α 对的符号确实会翻** ⇒ 不可读强（主文档 §3.3.11 A(3)）。
> * ⚠️ **Tier-1 的 `R²` 不是精确值，根因比"环境"更深**：① S2 选中口径 `0.8341` vs `0.8606`（两个 numpy），
>   **V2 在 ❌/✅ 之间翻**；② 改成**预注册固定网格**后两环境**仍**选出不同 hp（相邻 hp 的折内 CV 分数
>   **不可分辨**，测试 R² 却差 0.03）。⇒ **只有"成员固定"的统计量才稳**（整张网格 `min/中位/max`，
>   中位只差 0.006–0.011）；"前 5 名袋装"**更糟**（差 0.075）。⇒ **V2 改判「不可判定」**，
>   **V0/V1/V3/V4/V5 不变**（V5 用 0.62 也 ≫ 0.50）。
> * 两处"**99** 特征"应为 **98**；提交 log 的 bootstrap CI 用了**非默认 `--n-boot`**。
> * 详见主文档 **§3.3.11 A(3) 的 v27 反转框**、**§B 的环境摆幅表**、**§8.5 #28–#31**。
>
> ### 2026-10-09 **v26：C2/C3 v2 判决 + Tier-1 观测反演 + 文献对撞**
>
> * ~~⚠️ **`α` 依赖不成立**：粗网格看到 `cover` 差 `+5.0 dE`，但**网格加密后符号翻转**且极差
>   **萎缩到 `+1.0 dE`** ⇒ 证据指向 **`ε_c` 是 `(v,w,λ)` 的函数**（主文档 §3.3.11 A）。~~
>   ❌ **已被上面的 v27 反转：α 依赖成立但弱**（v26 那是拿 `--quick` 冒烟跑当判决）。
> * ⚠️ **`ε_c` 沿 λ 近似光滑一维函数**（4 阶多项式 R²=0.9904）⇒ **代理模型框架 (α) 死**：
>   实测**给 λ** 的参数-only Ridge 在最难的跨 L 切分上就 `R²=0.955`。
> * ✅ **观测反演框架 (β) 活着，但强度压不到一个数**：**不给 λ**、只凭有限 OBC 观测量，
>   跨 L 的 R² 落在 **0.62（鲁棒中位）– 0.86（最好-of-grid）**、跨 α **0.79–0.91** ⇒ 信息在，未到可发表强度。
>   **V5 判死路径在所有环境、两个口径下都通过（≥0.62 ≫ 0.50）⇒ Tier-2 值得投**。
> * ★ **文献对撞**：`U=0` 的准周期 SSH 模型、拓扑边界闭式、存在迁移率边——**都已有发表**
>   （[arXiv:2201.00988](https://ar5iv.labs.arxiv.org/html/2201.00988)）⇒ **科学内容在 `U≠0`**。
> * 新增脚本：`aa_ssh/aa_ssh_lyap_engine.py`（共享引擎）、`aa_ssh_c2c3_phase_map_v2.py`、
>   `aa_ssh_obc_features.py`、`tier1_mobility_edge_inference.py`；
>   设计书兼对齐文档：[`aa_ssh/设计_Tier1观测反演_20261009.md`](aa_ssh/设计_Tier1观测反演_20261009.md)。
>
> ### 2026-10-08 **v23：标签与度量定案 + 仓库重整**
>
> * **主标签 = `ε_c(λ, α)`** —— **迁移率边位置**（有限、**尺寸无关**）。
>   辅助：二分类「是否存在扩展态」；全局限域时用带心局域长度 `ξ = 1/γ(E≈0)`。
>   ⚠️ **不要用 `ξ_max = 1/min_E γ(E)`**：它在**扩展相里 `~ N` 发散**，只在局域相收敛
>   （v23 内更正，见 `MEMORY_INDEX.md` §5 第 21 条）。**拓扑只作诊断通道**。
> * **判决性度量 = 能否打败解析基线**；不是 acc、也不是单独看 R²。
> * **多标签 / 多任务必须先过双检验**（① 解析可约性 ② 两标签冗余度），
>   且**禁止用联合 acc 当主指标**（外部那条"拓扑+局域化双标签"建议的处置见 `MEMORY_INDEX.md` §5 #17）。
> * **仓库已重整**：顶层只留 5 个 `.py`（生产/环境入口）；其余归入 `aa_ssh/`（主线）、
>   `verify/`（验证）、`nonherm/`（已后置）、`report_tools/`、`archive/legacy_analysis/`。
>   **下文表格里的脚本名要加目录前缀**，见下方路径对照表。
> * ⚠️ **更正**：早期写的"两转变分离 `0.825` vs `0.925`"里的 `0.825` 是 **D2 的有限尺寸假象**；
>   尺寸无关真值在 **0.95–0.99**。结论（两边界分离）对，**数字与方向都要改**（主文档 §8.5 #16）。
> * ⚠️ **已决定但尚未向王远峰汇报**，确认前不要按 v22/v23 改 `方案_三栏三步走.md`。
>
> **Floquet 已降级归档**到 **[`floquet/`](floquet/README.md)**（6 脚本 + 3 日志，内部路径已改为 `__file__` 基准，从任何 cwd 可运行）。
> §3.3.2–§3.3.8 的结论**全部保留有效**，只是不再作为主轴。
> **v24（2026-10-08）已把这 1150 行正文搬出主文档** →
> [`floquet/FLOQUET_结论存档_20261006.md`](floquet/FLOQUET_结论存档_20261006.md)；
> 凡遇 `§3.3.2`–`§3.3.8` 引用，**去那里查同名小节**。

SSH-Hubbard 模型拓扑相识别（拓扑 ↔ 平庸）的机器学习项目。三条路线的同点对决：

| 轨道 | 方法 | 入口脚本 |
|------|------|----------|
| ① | 经典多体标量 → RBF-SVM | `baseline_ml.py --feat classical5` |
| ② | 经典特征 → Havlíček ZZ 特征图 → 线路 fidelity 核 → SVM | `qiskit_simulation/qkm_featuremap.py` |
| ③ | DQAP 物理原生态 → fidelity 核（K_ED 精确参照 + K_DQAP 变分） | `qiskit_simulation/qkm_u2_slice.py` + `qkm_ml.py` |

拓扑标签用 TBC Berry phase（γ_up，见 `build_topo_dataset.py`），DMRG 交叉验证在 `dmrg/`（Julia）。

## 环境（两个 Python + Julia，互不兼容）

| 环境 | 内容 | 安装 |
|------|------|------|
| conda `quspin_env`（py3.9） | 轨道① 经典 + `ssh_model.py` ED 数据生成 | `conda env create -f environment.yml` |
| pip（默认 env） | 轨道②③（qiskit/aer）+ ML 对决 | `pip install -r requirements-qiskit.txt` |
| Julia 1.11（`dmrg/`） | DMRG 交叉验证 | `cd dmrg && julia --project=.` |

依赖互斥原因：quspin 需要 numpy≤2.3，qiskit 轨道用 numpy 2.5。

## 运行

```bash
# 轨道① 经典（quspin_env）
python baseline_ml.py --feat classical5

# 轨道② 特征图 QKM（pip 环境）
python qiskit_simulation/qkm_featuremap.py --feat ee,dimer
python qiskit_simulation/qkm_featuremap.py --feat gap4,ee,dimer,s_occ,lam_half

# 轨道③ DQAP fidelity 核
python qiskit_simulation/qkm_u2_slice.py --M 3 --save-ed --warm-start
python qiskit_simulation/qkm_ml.py --M 3 --grid qiskit_simulation/qkm_featuremap.npz

# 数据重生成（可选，数据集已随仓库提交）
python build_topo_dataset.py --quick          # γ_up 标签烟测
python build_topo_dataset.py                  # 全量标签（13×13×7 网格）

# ★ v22/v23 主线（准周期 + 迁移率边）
python aa_ssh/aa_ssh_localization_verdict.py        # 方法验证（on-site AA 精确对照）+ 判决，约 6 min
python aa_ssh/aa_ssh_c2c3_phase_map.py              # (E,λ) 相图 + λ_c^loc(v/w) + α 依赖（闭式判决）
python aa_ssh/aa_ssh_lyapunov_check.py --quick      # 尺寸无关判据 ξ_max(λ)

# ★ v26 新增（2026-10-09）
python aa_ssh/aa_ssh_c2c3_phase_map_v2.py --refine  # C2/C3 v2：稳健 ε_c + λ_c^loc 区间（约 4 min，生产）
python aa_ssh/aa_ssh_obc_features.py --selftest     # Tier-1 特征提取器自检（不需要 QuSpin）
python aa_ssh/tier1_mobility_edge_inference.py      # Tier-1：有限 OBC 观测 → ε_c（首次 17 min 算标签，之后走缓存约 1.5 min）

# ⚠️ v27 警告：两个脚本都有 --quick，那是**冒烟自检**，会把 λ 扫描/α 个数/λ 探针全部砍小
#    ⇒ **--quick 的输出不能当判决**（v26 犯过这个错，见主文档 §8.5 #25）。
# ⚠️ v27 警告：tier1 的 R² 带 ±0.03 的**环境摆幅**（不同 Python/numpy 给出不同数字，判决不变）
#    ⇒ 引用数字时请连同 python 路径与 numpy 版本一起记录（主文档 §8.5 #30）。
python aa_ssh/tier1_mobility_edge_inference.py --reuse-labels
# 与 QuSpin 多体 ED 对账（需 quspin 环境 py3.9）
C:\Users\32493\miniconda3\envs\quspin_env\python.exe aa_ssh/aa_ssh_obc_features.py --quspin-check

# 验证脚本（支撑已定结论；从任何 cwd 均可）
python verify/ph_symmetry_check.py                  # 50 条判据：半满电子-空穴对称性
python verify/berry_tbc_contrast_check.py           # TBC 标签机制最小对照
python verify/audit_phase_label.py                  # F1–F11 信息含量审计
```

`run.py` 会自检当前环境并打印以上命令。

## 目录结构

```
data_creation/
├── MEMORY_INDEX.md         ★ 一页式记忆索引（第一站）
├── README.md               本文件
│
├── ssh_model.py            quspin ED 数据生成（generate_dataset）
├── baseline_ml.py          ① 经典三栏（gap4/ent8/classical5）
├── kernel_ml_utils.py      共享 kernel / SVM / CV 层
├── build_topo_dataset.py   γ_up 拓扑标签（TBC Berry phase）
├── run.py                  仓库薄入口：环境自检 + 打印各轨道命令
│        ↑ **顶层 5 个生产入口 .py**（2026-10-08 重整后）
│          ＋ 一次性探针（不进生产链，但结论靠它们复核）：
│          `B_benchmark_probe` / `mb_berry_probe` / `resta_bias_probe` / `zl_mb_probe` /
│          `bulk_gap_probe` / `delta_map` / `ff_es` / `kernel_acc_check`
│
├── aa_ssh/                 ★ v22/v23 主线：准周期 + 迁移率边（脚本 + README + Tier-1 设计书）
├── verify/                 可复现验证脚本（8 个，支撑已定结论）+ README
├── nonherm/                非厄米支线（已后置）+ README
├── report_tools/           出图 / PPT 工具 + README
├── floquet/                Floquet 支线（**已归档**，见其 README.md）
├── report_classical5/      ① 论文报告产物
├── qiskit_simulation/      ②③ 量子路线（特征图 / DQAP / 三栏对决）
├── dmrg/                   Julia DMRG（ITensors，Project/Manifest 已锁）
├── a_route/                ★ 2026-11 A 路线：论文骨架 `A_paper_skeleton.md` + 缺口表 `A_gap_table_20261124.md`
├── QME_1D04/               ★ 1D-04 键调制 XXZ 的文献/对照笔记
├── QCNN/                   ★ QCNN 机制 pilot（QCNN-0→11）：过渡带框架 / N80 测量预算 / swap 核 vs 特征端；入口 `QCNN/README.md`
├── SmoQyDQMC/              ★ DQMC 数据供给支线（pilot → checkpoint → hst），与 `aa_ssh` 无依赖
├── archive/                已归档：pilots/ probes/ verification/ 4picture/ **legacy_analysis/**
├── environment.yml + requirements-qiskit.txt
└── *.npz                   数据集（见下）
```

## 数据文件

| 文件 | 内容 |
|------|------|
| `topo_dataset_full.npz` | (t1,t2,U) 网格 + γ_up 拓扑标签 |
| `ssh_dataset_L8_labelgrid.npz` | L=8 OBC 多体特征（gap4/ee/dimer/s_occ/lam_half） |
| `ssh_dataset_L6.npz` / `_refined` | L=6 早期口径数据 |
| `baseline_results*.npz` | ① 各特征集 SVM 结果 |
| `qiskit_simulation/qkm_featuremap*.npz` | ② 核矩阵 + drop-in `K_DQAP` 别名 |
| `qiskit_simulation/qkm_grid_M3.npz` | ③ DQAP 态 fidelity 核 |
| `dmrg/dmrg_dataset.npz` | DMRG 交叉验证 |
| `test_smoke.npz` | 新增 Δ/μ/ΔU 三项后的烟测网格（288 点，`--labels off`，拓扑字段为 NaN/0） |
| `test_smoke_labels.npz` | 方案 B Z₂ 电荷 Berry phase 标签（L=4，288 点；**54% 未定，暂勿当标签用**，见下） |

## 审计与修正记录（2026-09-28 ~ 10-02，重要）

主线方向已修正，**改动前请先读**：

> ## ★★ 2026-10-06 晚 **v22：主轴已改**（详见 [`MEMORY_INDEX.md`](MEMORY_INDEX.md) 与主文档 **§0**）
>
> **新主轴**：**准周期（Aubry–André）hopping 调制下的 SSH(-Hubbard)**，标签取
> **迁移率边 `ε_c(λ,α,φ)`** 或 **`(ν, 局域/扩展)`**；**特征仍用 OBC 能谱/纠缠熵**；
> **拓扑那一半只作诊断通道**（其边界是闭式几何平均 ⇒ 解析可约）。
> **Floquet 降级归档到 [`floquet/`](floquet/README.md)**（结论全部保留有效）。
> 依据：主文档 §3.3.9（**两转变分离** `0.825` vs `0.925`；**存在迁移率边**）。
> ⚠️ **已决定、尚未向王远峰汇报** —— 确认前不要按 v22 改 `方案_三栏三步走.md`。
>
> 下面是 **2026-10-02 的旧版任务块**，**保留作历史**（其"走 `t2′` 轴、非厄米后置"的排序已被 v22 取代）：

> 🎯 **下一步任务已定（2026-10-02）：走厄密的「长程跃迁 `t2′`」轴，非厄米后置。**
> 任务清单 T1–T5 见 `主线修正备忘_相分类信息含量审计_20260928.md` **§3.6**。
> 建议顺序：**T1 读文献 → T2 零对照（目标 1b）→ T3 `t2′` 建模 → T4 评估协议 → T5 新标签源（最大瓶颈）**。
>
> ✅ **非厄米「前置准备」已做完（2026-10-04，但排序不变）**：框架层**四篇文献**精读完毕（其中两篇结论**公开对立**），
> 单粒子非厄米 SSH 已跑通（`nh_ssh_gbz_check.py`，**A–H 八组检查全过**）。F1–F8 状态表见
> `非厄米方向_可行性评估_20260929.md` **§9.1**（**F1–F8 全部敲定，文献已查齐**；余下只有实现类待办）。
> ⚠️ 三条会影响写法的结论：**`σ_z H σ_z = −H` 是 SLS 而非手征对称**；
> **非厄米 1D 的分类群是 Z 不是 Z₂ ⇒ 方案 B 的 Z₂ 标签不可移植**；
> **「冗余方向」原则**（主文档 §3.3.1）：Floquet 交错驱动与 Holstein(site) 声子**同样**只做均匀重标度 ⇒ **相边界不动**；
> 要动边界必须**键非均匀**。**主线 `t2′` 排序不变。**
> 结论摘要见 `主线修正备忘_相分类信息含量审计_20260928.md` **§3.6.1**。

| 文档 | 内容 |
|------|------|
| `主线修正备忘_相分类信息含量审计_20260928.md` | **主文档（当前 v24，约 1130 行）**。审计发现拓扑标签 U 无损且 ≡ `sign(t2−t1)`；重新划定主线；文献定位；L1/L2/L3 对齐层次；Mott/拓扑可分性；三目标与文档一致性修复项；**§3.3.1「冗余方向」规则**；**§3.3.9 准周期分离性与迁移率边**；**§3.3.10 C 系列判决 + ML 标签/度量定案**；**§8 跨模型记忆接口**。⚠️ **§3.3.2–§3.3.8（Floquet）已搬到 [`floquet/FLOQUET_结论存档_20261006.md`](floquet/FLOQUET_结论存档_20261006.md)**；§3.3.1 的实例与 §3.6 的旧任务搬到 [`archive/已排除方向_20261004.md`](archive/已排除方向_20261004.md)；§7 全文搬到 [`变更记录_全文.md`](变更记录_全文.md) |
| `方案B_Z2标签_实现与验证记录_20260929.md` | 方案 B（多体 Z₂ 电荷 Berry phase）实现与失败分析；**文档 `SSH_Zak_Phase_完整原理.md` §5.3 的 `e^{iπŜ^z}` 投影公式经数值验证不适用**；54.2% 未定点的成因 |
| `非厄米方向_可行性评估_20260929.md` | 候选方向（**已六次修订，已后置**）。确认现有 Δ/μ/ΔU 均厄米；**OBC 实非互易性是规范自由度 ⇒ 对 ML 零信息**；环上唯一不变量 `G=Σg_i`；**「EDITH 内置非厄米 Hubbard」经核实为假**；§4.5 精读 arXiv:2508.01072；§4.6 中文综述独立验证 Part J；**§4.7 三篇框架文献精读（含 Meden 与 Sim 两家公开对立）**；**§4.8 单粒子非厄米 SSH 跑通 + 三个数值陷阱**；**§4.9 第四篇 PRX 9, 041015（SLS/CS 更正、Z 而非 Z₂、Eq.(52)、附录 I 精确解）**；**§9.1 F1–F8 前置清单状态表** |

### 路径对照表（2026-10-08 重整后 —— **下方表格里的脚本名要加这个前缀**）

| 原位置（仓库根） | 新位置 |
|---|---|
| `audit_phase_label.py`、`check_mott_vs_topo.py`、`phase_blind_audit.py`、`t2p_structure_check.py`、`qkm_staggered.py`、`build_z2_labels.py`、`berry_tbc_contrast_check.py`、`ph_symmetry_check.py` | **`verify/`** |
| `aa_ssh_separation_check.py`、`aa_ssh_mobility_edge_check.py`、`aa_ssh_lyapunov_check.py`、`aa_ssh_localization_verdict.py`、`aa_ssh_hubbard_mobility_edge.py`（+ 各自 `*_log.txt`） | **`aa_ssh/`** |
| `nh_ssh_gbz_check.py`、`nh_quspin_probe.py` | **`nonherm/`** |
| `report_classical5.py`、`report_qkm.py`、`report_fig3_8feat.py`、`make_assets.py`、`make_deck.py`、`export_render.ps1` | **`report_tools/`** |
| `analyze_gap.py`、`analyze_gap_pca.py`、`analyze_entanglement.py`、`analyze_zak_vs_gap4.py`、`visualize_ssh_phases.py`、`ED_DMRG_compare.py/.jl` | **`archive/legacy_analysis/`** |
| `_patch_generate_dataset.py` | **已删除**（一次性补丁，已应用） |

> 移动时所有脚本内部的"基准目录"已改为**仓库根**，因此 `join(BASE, "*.npz")`、
> `sys.path.insert(0, BASE)`、`os.chdir(BASE)`、`--data-dir` 默认值**行为与移动前一致**；
> **从任何 cwd 都可直接运行**。⚠️ 若再移动一层，**必须同步改这个基准**。

配套脚本：

| 脚本 | 用途 |
|------|------|
| `audit_phase_label.py` | 审计 F1–F11：标签 U 无损性 / 闭式阈值等价性 / 临界点位置（只需 numpy） |
| `check_mott_vs_topo.py` | Mottness 与拓扑的**正交性**检验 + 可分性 CV |
| `qkm_staggered.py` | 新数据集的 QKM/kernel 首测 + **物理自检**（Δ 生效 / μ 旁观者 / ΔU 非旁观者） |
| `build_z2_labels.py` | 方案 B 标签生成器（含强制 U=0 自检；**当前在 Δ≠0 区域失效**） |
| `nh_quspin_probe.py` | 非厄米判定 A–J：QuSpin 非厄米能力（源码+逐元素）、`eigh`/`eigsh` 静默出错、双正交与简并陷阱、规范自由度、`t₁=√(t₂²+γ²)` 复现。**用 `quspin_env` 解释器跑** |
| `floquet/floquet_ssh_probe.py` | **单粒子 Floquet SSH（A–E 五节全过，`--quick` 约 90 s）**：Magnus-GL2 单周期传播子 → 准能谱；**交错驱动的 `J₀(2V/Ω)` 均匀重标度负对照**（Ω=320 时 5.9e-9）；**五剖面**（+`cell_alt`）相边界；**π 模搜索**。结论：**只有 `cell_alt` 能移动边界到 `t₂·J₀(2V/Ω)`**。**已归档到 `floquet/`**（v22）。见 `floquet/FLOQUET_结论存档_20261006.md` §3.3.1 F、§3.3.8 |
| `floquet/floquet_HF2_formula_check.py` + `floquet/floquet_HFtau_check.py` | **Floquet 有效哈密顿量的闭式与原点（K1–K6 + A/B 全过，`exit=0`）**：`H_F = H_0 + ([H_0,[D,H_0]] − ¼[D,[D,H_0]])/Ω² + O(Ω⁻⁴)`；**奇偶性定理**（固定 `τ=0` 只含偶次幂）；**唯一手征原点 `τ = T/4`**，`H_F^rot(T/4) = H_0 − K₂/(4Ω²)`。⚠️ `floquet_HFtau_check.py` 的 **C 节已知有缺陷、不计入判据** |
| `floquet/floquet_winding_probe.py`、`floquet/floquet_label_state_probe.py`、`floquet/floquet_HF2_check.py` | Floquet 单粒子标签构造 / 标签的「态」与「原点」/ 纯测量记录。**均已归档到 `floquet/`**（其 README 有清单与已知缺陷） |
| `aa_ssh_separation_check.py` | ★ **v22 主线**：准周期 hopping 调制 SSH，**局域化转变 vs 拓扑转变是否分离**（`L=400` 胞 × 4 个相位）。结论：**分离**（`λ_c^topo=0.925` vs `λ_c^loc=0.825`），且拓扑边界**逐点命中几何平均闭式**。见主文档 §3.3.9 |
| `aa_ssh_mobility_edge_check.py` | ★ **v22 主线**：**迁移率边**扫描（`D2` 随准能分箱，`N=1000` 格点）。结论：**存在迁移率边**（低能端扩展 `D2≈0.80~0.86`、高能端体局域 `D2≈0.24` 且边缘权重 0），且 `ε_c` 随 `λ` 向谱心内移。见主文档 §3.3.9 |
| （**计划中**）`phonon_mf_ssh_probe.py` | 绝热自洽平均场：**site(Holstein) vs bond(SSH) 声子**，判后者效应能否被已有 `Δ`/`U_eff` 复现。见主文档 §3.3.1 C |
| `nh_ssh_gbz_check.py` | **单粒子非厄米 SSH 核验（A–H 八组，`exit=0`）**：GBZ 半径闭式（Eq.13 ⟷ Eq.15 两条独立推导互撞 1.8e-15）、非布洛赫缠绕数**四路**互撞、朴素 Bloch 负对照、`\|t₂\|<γ/2` 四相变点、`t₃≠0` 非圆 GBZ、**SLS vs CS**、**对撞 PRX 9, 041015 的 Eq.(52) 与附录 I 精确解**。**纯 numpy/scipy，用默认解释器即可** |

**文献库**：`C:\Users\32493\Desktop\tbc_lit\` —— 已读全文的 PDF（`.txt` 抽取文本用完即删）。

**Floquet 方向新增三篇（2026-10-06）**：Bukov–D'Alessio–Polkovnikov, Adv. Phys. **64**, 139 (2015)
（arXiv:1407.4803，高频展开 / Magnus 收敛性 / 三类驱动）；Rudner–Lindner–Berg–Levin, PRX **3**, 031005 (2013)
（arXiv:1212.3324，反常 Floquet 拓扑与 π 模）；Luo–Xie–Wu, PRA **76**, 051802(R) (2007)（非线性 CDT）。
结论见 `floquet/FLOQUET_结论存档_20261006.md` **§3.3.2**：我们的模型 = **Dunlap–Kenkre 类**；`H_eff` **原理上看不见 π 模**；
Magnus 收敛判据 **Eq.(63)** 与「偏移量 vs 可信度」权衡的对应。
其中 `REVIEW_Meden_2303.05956_methodology_report.md`（Meden 综述 63 页）与
`REVIEW_Kawabata_1812.09133_report.md`（PRX 分类论文 52 页）是两份精读报告，
内含可直接复用的定理、EP 排除政策与"**该综述对 GBZ/趋肤效应/纠缠熵完全没有**"的明确清单。

## ⚠️ 口径警示（勿破坏）

拓扑标签与特征使用**不同尺寸/边界条件**：

- **标签**：L=4 cell（8 sites），PBC/TBC，γ_up Z2 Berry phase（`tbc_berry_scan`）
- **特征**：L=8 sites，OBC（`ssh_dataset_L8_labelgrid.npz`）
- 对齐由 `load_grid()` / `build_features_grid()` 内部 `np.allclose` 校验 t1/t2/U 轴，
  选点一律按 C 序展平 idx 数学，**不要手动重排点集**（L 口径坑）。
- `ssh_dataset_L6*.npz` 为早期口径，仅作对比，不作标签来源。

> **口径勘误（2026-09-29 实测）**：上表写「特征：L=8 sites」，但 `ssh_dataset_L8_labelgrid.npz`
> 中 `L = 6`，即 **6 个 cell = 12 sites**（自旋轨道 24，半满总电子 12）。文件名里的 "L8" 与
> 数组里的 `L` 不一致，**以数组为准**。另：`ssh_model.py` 的 `L` 参数含义是
> **cell 数**（内部 `Nf=(L//2, L//2)`，总电子数 = L）。
>
> 三套口径对照：
>
> | 数据 | cell 数 | site 数 | 自旋轨道 | 半满总电子 |
> |---|---|---|---|---|
> | 特征 `ssh_dataset_L8_labelgrid.npz` | 6 | 12 | 24 | 12 |
> | 拓扑 `topo_dataset_full.npz` | 4 | 8 | 16 | 8 |
> | `test_smoke_labels.npz`（方案 B） | 4 | 8 | 16 | **4**（每通道 2） |


## archive/ 说明

`archive/` 是使命已完成的验证基础设施，仅作参考、不参与主流程。

> **2026-10-08 清理**：删除了**三处零引用**（活跃代码 / archive 内部代码 / md 文档 均无引用）的死脚本。
> 删前**全部已 git 跟踪** ⇒ 需要时可 `git checkout <commit> -- <path>` **原样恢复**。
> 判据是脚本依赖扫描（见提交信息），不是"看起来像"。

| 目录 | 现状 |
|---|---|
| `legacy_analysis/` | 2026-06~08 一次性探索（`analyze_*.py`、`visualize_ssh_phases.py`、`ED_DMRG_compare.py/.jl`）—— **仍被本文档引用，保留** |
| `pilots/` | DQAP 管线闸门。**已删** `pilot_gate5.py`、`pilot_part_c.py`（零引用） |
| `4picture/` | 一次性 PCA。**已删** `analyze_v0_slice.py`、`visualize_4picture.py`（零引用）+ `4picture.zip`（已解压目录的压缩包，2.3 MB） |
| ~~`probes/`~~ | **整目录已删**：8 个探测脚本 + 4 个 npz，三处零引用；且脚本本来就要手工修 `sys.path` 才能跑 |
| ~~`verification/`~~ | **整目录已删**：2 个 Zak/winding 校验脚本，三处零引用 |

**另删**：`qiskit_simulation/_degen_audit.py`、`_probe_adjoint_cost.py`、`_probe_worker.py`（下划线临时探针，零引用）；
`qiskit_simulation/_smoke_q1|_smoke_q2|_smoke_rows2|_smoke_s1/`（烟测行缓存）；
`dmrg/dmrg_dataset_L20_20x20x5.jld2`（426 KB 中间产物，已转成 `dmrg_dataset.npz`）。
