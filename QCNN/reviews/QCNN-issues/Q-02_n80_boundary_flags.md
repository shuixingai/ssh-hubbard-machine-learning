# Q-02 — N80 边界 flag：`not_reached` 与 `at_or_below_min_grid` 在下游是否被读成同一件事

- 优先级：**P1** ｜ 类型：口径 / 边界 ｜ 状态：`OPEN`
- 一句话：N80 的四个 flag 语义不同（插值 / 最小网格点就过线 / 没到 / oracle），但下游表里
  只写“未达”或“未达（0.797）”；需要确认有没有把“网格不够细”读成“方法达不到”，
  以及 `at_or_below_min_grid` 的值被写在“N80”列里时会不会被当成“插值得到的 N80”。

## 可核查的声明（作者当前写下的）

1. `README.md` 主表（第 10-16 行）：
   > qcnn_pooling：未达（Gtr8 0.797）；rbf_svm / knn：未达（Gtr8 0.766）；equivariant/nonlocal：未达；
   > 只有 swap 59.1、CNN 3373、ridge 3761 写出了数值。
2. `QCNN11_compare_g002_jitter03_交叉对照_总表.md` §2 N80 汇总表同样把三者写“not_reached”。
3. 总表 §4 与 `README.md:20` 的结论：“1/25”是“swap 核 N80 总测量数 ÷ 特征端 N80 总测量数”。

## 证据包

| 材料 | 位置 |
|---|---|
| flag 的四种取值与判据 | `kernel_compare.py:393-428`（`at_or_below_min_grid` 在 `ga[0] >= target` 时返回 `n80 = gx[0]`） |
| 汇总函数 | `kernel_compare.py:430-520` |
| JSON（三档） | `results/qcnn11_formal_g002_jitter03/*_20261228_154633.json`、`..._xrow_hi/*_20261228_224322.json`、`..._d7/*_20261229_121442.json` → `n80.by_learner.*.{2,4,8}.{flag,n80,grid_accuracy}` |
| 下游表 | `QCNN11_compare_g002_jitter03_交叉对照_总表.md` §2（第 66-80 行附近）、`README.md` 第 10-16 行 |
| 结果档 | `QCNN11_compare_g002_jitter03_结果.md` 第 20-40 行 |

## 判定规则

| 情形 | 判定 | 依据 |
|---|---|---|
| 下游每处都能从 flag 正确读出语义（未达 = 网格最大点没到；at_or_below = 最小点就过） | **PASS** | 逐处给 flag + 原值 |
| 有地方把 `not_reached`（网格不够细）写成“该方法到不了 0.8” | **FAIL** | 给那一句的原话 + 反例（该学习器在更大网格/同档别的 Gtr 上过了） |
| 有地方把 `at_or_below_min_grid` 的 4096 当成“插值 N80=4096” | **FAIL** | 给那一句 + 代码判据 |
| 材料不足 | **UNSURE** | — |

## 已知事实（本地预查）

- **xrow_hi 档**（shots 256/1024/4096，Gtr 2/4/8）：
  - `classic_cnn.8` → `interpolated`，`n80 = 3373.43`，`bracket [1024, 4096]`
  - `feature_ridge.8` → `interpolated`，`n80 = 3761.06`
  - `qcnn_pooling.8` → `not_reached`，`grid_accuracy[4096] = 0.796875`（离 0.8 差 0.003125；16 个测试样本下 < 1 个样本）
  - `classical_rbf_svm.8` / `classical_knn.8` → `not_reached`，`0.765625`
- **d7 档**（唯一网格点 shots=4096）：`classic_cnn.8` 与 `feature_ridge.8` → `at_or_below_min_grid`，`n80 = 4096.0`；
  其余为 `not_reached`。`n80.by_learner.fidelity_kernel_svm_exact.*` → `not_applicable_statevector_oracle`。
- `at_or_below_min_grid` 的 4096.0 是**下界**（“达到 0.8 所需预算 ≤ 4096”），不是插值结果；
  在只有单一网格点（d7）时它与插值在同一个网格点上无法区分，flag 是唯一区分手段。
- 同一学习器 qcnn_pooling 在 d7（仅 3 个 Gtr 的 4096）与 xrow_hi（256/1024/4096）里都是 `not_reached`，
  但 d7 的 `grid_accuracy` 只有 4096 一个点 → 这是“单一网格点”的 `not_reached`，不等于“换了网格也不行”。

## 反方观点

> “flag 是给内部写的，正文里‘未达’就是简写；总表 §4 是统计口径说明，读者不会误读。”

## 交付要求

按 `FINDINGS_TEMPLATE.md` 写 `findings_Q-02.md`；§1 逐条列 flag 原值；§2 若无可改之处，
明确写“下游表建议补一句脚注：未达 = 网格内最大值 < 0.8，不等于方法不可达”。

## Prompt（可直接复制：先贴 `PROMPTS.md` §0 通用契约，再贴这一段）

```text
审核 issue Q-02（N80 边界 flag 语义与下游误读）。
请判定：
1. not_reached / at_or_below_min_grid / interpolated / not_applicable_statevector_oracle 四个 flag 的判据（kernel_compare.py:393-428）；
2. 三份正式档 json 里 n80.by_learner.*.{2,4,8}.flag 分别落在谁头上；
3. 下游文档（总表 §2、README 主表、g002 结果档）有没有把 flag 语义写错或漏写。

证据：
- kernel_compare.py:393-428、430-520
- results/qcnn11_formal_g002_jitter03/*.json、..._xrow_hi/*.json、..._d7/*.json 的 n80 字段
- QCNN11_compare_g002_jitter03_交叉对照_总表.md §2、README.md:10-16

输出：findings_Q-02.md（按 FINDINGS_TEMPLATE.md）。
```
