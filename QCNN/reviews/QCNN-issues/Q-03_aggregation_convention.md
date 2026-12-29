# Q-03 — 聚合口径冲突：逐点 4-seed 均值 vs 跨 Gtr 的 cell 均值

- 优先级：**P1** ｜ 类型：数字一致性 ｜ 状态：`OPEN`
- 一句话：同一批 JSON 的同一组数被两种聚合层用成了两套数字——
  “每 (shots, Gtr) 的 4-seed 均值”与“同一 shots 档下全部 cell（含 Gtr 2/4/8）的平均”。
  需要确认：文档是否标注用的是哪一层、有没有把两套数并排比较。

## 可核查的声明（作者当前写下的）

1. `README.md` 主表（第 10-16 行，已加口径脚注）：写的是**跨 Gtr 的 cell 均值**
   （ridge 0.71 / cnn 0.72 / qcnn 0.72 / rbf 0.76 / knn 0.74；括号内为 Gtr8 逐点 0.81 / 0.84 / 0.80 / 0.77 / 0.77）。
2. `QCNN11_compare_g002_jitter03_交叉对照_总表.md` §1 的两张表：xrow 表是**跨 Gtr 的 cell 均值**；
   但 `QCNN11_compare_g002_jitter03_结果.md` 第 20-30 行是**每 (shots,Gtr) 的 4 seeds 均值**。
3. 总表 §6 第 1-2 条与“结论”段用 0.73 / 0.81 这类数做并排比较，用的是哪一层未标注。

## 证据包

| 材料 | 位置 |
|---|---|
| points 定义（同一点聚合） | `kernel_compare.py:584-600`（`_aggregate(group)` 对同 (shots,swap,Gtr) 的 4 个 seed 求 mean/std） |
| cells / points 两层并存 | `kernel_compare.py:674-676`（`"points": points, "cells": cells`） |
| xrow_hi JSON | `results/qcnn11_formal_g002_jitter03_xrow_hi/qcnn11_compare_3x3_s17_20261228_224322.json` → `cells[*].learners.<lm>.accuracy`、`cells[*].n_train_groups`、`cells[*].shots_per_axis_per_sample`、`points[*].learners.<lm>.accuracy.mean` |
| g002 主档 JSON | `results/qcnn11_formal_g002_jitter03/qcnn11_compare_3x3_s17_20261228_154633.json`（同字段，96 cells / 24 points） |
| 文档 | 总表 §1（xrow 表 + 并排表）、`QCNN11_compare_g002_jitter03_结果.md` 第 10-40 行、`README.md` 第 8-18 行 |

## 判定规则

| 情形 | 判定 | 依据 |
|---|---|---|
| 全篇只用一套口径，或两套出现但**每一处都标注**了是哪一层 | **PASS** | 给每个表头/图注的实际文字 |
| 两套数被并排比较（如 0.72 vs 0.80）而不说明聚合层 | **FAIL** | 给原句 + 两组数各自的来源 |
| 同一条结论里数字前后不一致（同一方法两个不同的“4-seed 均值”） | **FAIL** | 给两处原话 |
| 材料不足 | **UNSURE** | — |

## 已知事实（本地预查）

- 4096 shots、**跨 Gtr 平均（12 cells）**：ridge 0.7135 / cnn 0.7240 / qcnn 0.7240 / rbf 0.7604 / knn 0.7448。
- 4096 shots、**只 Gtr=8（4 cells）**：ridge 0.8125 / cnn 0.8438 / qcnn 0.7969 / rbf 0.7656 / knn 0.7656。
- 两套差最大的是 cnn：0.7240 vs 0.8438（差 0.12）；ridge 差 0.10；qcnn 差 0.07。
- 注意：跨 Gtr 这一层的 std（0.10–0.15）里**混进了 Gtr 的变动**，不是纯 seed 噪声；
  文档的 `seed-std 0.08–0.11` 是“每个 (shots,Gtr) 内 4 seeds 的 std”，与它不是一个东西。
- `kernel_compare.py:584-600` 的 `points` 是 4-seed 的一层，`cells` 是 1-seed 的一层；
  两者都不等于“跨 Gtr 平均” —— 后者是**文档自算**的一层（`_compute_n80` 里的 `np.mean(accs)` 就是这个层）。
- `n80.by_learner.*.*.grid_accuracy` 就是这一层（它对同一 Gtr 下、同一 learner 的不同 shots 取 mean）。

## 反方观点

> “`n80` 是逐 Gtr 的，拿它的 grid_accuracy 就是正确的；README 已加脚注，读者能对照。”

## 交付要求

按 `FINDINGS_TEMPLATE.md` 写 `findings_Q-03.md`；§1 要有一张“数据源 × 聚合层 × 出现位置”的对照表。

## Prompt（可直接复制：先贴 `PROMPTS.md` §0 通用契约，再贴这一段）

```text
审核 issue Q-03（聚合口径冲突）。
请把“同一批 JSON、同一个 shots 档”下的两组数复算出来，并核对每份文档用的是哪一组：
- 4096 shots、跨 Gtr 2/4/8 平均（12 cells）：ridge / cnn / qcnn / rbf / knn
- 4096 shots、只 Gtr=8（4 cells）：同上五个

证据：
- results/qcnn11_formal_g002_jitter03_xrow_hi/qcnn11_compare_3x3_s17_20261228_224322.json 的 cells[*]（注意区分 cells 与 points 两层）
- kernel_compare.py:584-600、674-676
- QCNN11_compare_g002_jitter03_交叉对照_总表.md §1、QCNN11_compare_g002_jitter03_结果.md 第 20-30 行、README.md 第 8-18 行

判定：若两套数被并排比较而未注明聚合层 -> FAIL 并给出原句；若每处都标注 -> PASS。
只做算术与读文件，不得运行脚本。

输出：findings_Q-03.md（按 FINDINGS_TEMPLATE.md）。
```
