# Q-01 — N80 的 `total_train_measurements` 换算式与“训练组数 / 训练样本数”单位混淆

- 优先级：**P1** ｜ 类型：口径 / 单位 ｜ 状态：`OPEN`
- 一句话：`total_train_measurements` 在代码里用 `n_train_samples` 做基数（Gtr=8 时为 16），
  而同一项目里 `n_train_groups`（Gtr=8 时为 8，名叫 “groups”）也在用；两者是 2 倍关系
  （`C(16,2)` vs `C(8,2)`，或 `16` vs `8`）。需要确认代码与文档写的是同一套、并且没有地方把 “组” 当 “样本” 基数。

## 可核查的声明（作者当前写下的）

1. `QCNN11_compare_g002_jitter03_交叉对照_总表.md` 第 50 行附近：
   > swap@Gtr8/59 pair-shots = C(16,2)×59 ≈ 7,095 次；xrow@Gtr8/4096 = 16×3×4096 = 196,608 次
2. 总表 §2 / README 主表：swap 总训练测量 ≈7,095；特征端 162k–181k（CNN 161,925 / ridge 180,531）。
3. 代码 `kernel_compare.py:437-441` 的 docstring：
   > feature arm `n_train * 3 * shots`；swap arm `C(n_train, 2) * swap_shots`
   且 `kernel_compare.py:493-500` 对 swap 用 `n_train*(n_train-1)/2*n80`、对特征端用 `n_train*3*n80`。

## 证据包

| 材料 | 位置 |
|---|---|
| 公式 docstring | `kernel_compare.py:437-441` |
| `n_train` 的取值 | `kernel_compare.py:462`（`n_train = int(p.get("n_train_samples", 0))`）、`kernel_compare.py:340`（cell 字段 `n_train_samples`） |
| 两个分支赋值 | `kernel_compare.py:493-500` |
| 汇总口径 | `kernel_compare.py:584-600`（points 的 `_aggregate` 与 `n_train_samples` 回填） |
| JSON | `results/qcnn11_formal_g002_jitter03/qcnn11_compare_3x3_s17_20261228_154633.json` → `n80.by_learner.fidelity_kernel_svm_swap.8.{n80,total_train_measurements}`、`cells[*].n_train_samples`（Gtr=8 应为 16） |
| JSON | `results/qcnn11_formal_g002_jitter03_xrow_hi/qcnn11_compare_3x3_s17_20261228_224322.json` → `n80.by_learner.{feature_ridge,classic_cnn}.8.{n80,total_train_measurements}` |
| 文档 | `QCNN11_compare_g002_jitter03_交叉对照_总表.md` 第 50 行附近、§2 表 |

## 判定规则

| 情形 | 判定 | 依据 |
|---|---|---|
| 代码公式与 JSON 数值自洽，且文档的“组/样本”用词与 `n_train_samples` 一致 | **PASS** | `n80…total_train_measurements == C(n_train,2)·n80`（swap）或 `n_train·3·n80`（特征）逐位成立；文档写的是“训练样本数” |
| 自洽但与文档用词冲突（文档写“组”，代码用“样本”） | **FAIL（文档侧）** | 只需改文档措辞或加一句定义；不改数字 |
| 不自洽（如 JSON 的 `total` 不等于公式代入值） | **FAIL（代码侧）** | 必须给反例数值 |
| 材料不足（拿不到字段） | **UNSURE** | — |

## 已知事实（本地预查，可当反例参照）

- Gtr=8 时 `cells[*].n_train_samples = 16`（每类 16 组 → 2×8 = 16 个训练样本）。
- `n_train*(n_train-1)/2*59.12573409536325 = 7095.088` ✓（JSON 里的 swap total 正是这个数）。
- 若误用“组”做基数：`C(8,2)*59.1 = 1655.5`（差 4.3 倍）；若特征端误用组数：`8*3*3761 = 90,264`（差一半）。
- 特征端两个 total：ridge 180,531 / CNN 161,925 —— 这两个都只在 `interpolated` 分支才写入；`not_reached` 时字段为 `null`。

## 反方观点

> “`n_train_samples` 就是‘训练样本数’，代码 docstring 写得很清楚；文档里‘组’只是口语，
> 读者按 16 个样本理解没问题。”

## 交付要求

按 `FINDINGS_TEMPLATE.md` 写 `findings_Q-01.md`，§1 必须列出你亲自核对的三条等式（swap / 特征端 / 文档那句）及其证据。

## Prompt（可直接复制：先贴 `PROMPTS.md` §0 通用契约，再贴这一段）

```text
审核 issue Q-01（N80 total_train_measurements 换算式与单位）。
请判定：kernel_compare.py 中 total_train_measurements 的公式用的是 n_train_samples 还是 n_train_groups；
文档里“C(16,2)”“16×3×4096”的说法与代码是否同一单位；有无差 2 倍/4 倍的隐患。

证据：
- kernel_compare.py:430-441, 462, 493-500
- results/qcnn11_formal_g002_jitter03/qcnn11_compare_3x3_s17_20261228_154633.json
  → n80.by_learner.fidelity_kernel_svm_swap.8.{n80,total_train_measurements}；cells[*].n_train_samples
- results/qcnn11_formal_g002_jitter03_xrow_hi/qcnn11_compare_3x3_s17_20261228_224322.json
  → n80.by_learner.feature_ridge.8.{n80,total_train_measurements}
- QCNN11_compare_g002_jitter03_交叉对照_总表.md 第 50 行附近、§2

输出：findings_Q-01.md（按 FINDINGS_TEMPLATE.md）。
```
