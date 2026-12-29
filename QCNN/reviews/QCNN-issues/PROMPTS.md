# 审核 prompt 集（静态、不烟测）

> 用法：把 **§0 通用契约** 全文 + 对应 `Q-xx_*.md` 的「§ Prompt（可直接复制）」整段，
> 作为一个 prompt 交给另一个 AI。审核者只读文件，不执行任何 QCNN 脚本。

---

## §0 通用契约（每条 issue 都先贴这一段）

```text
你是独立审核者。任务：对一个已写成文档/JSON 的研究结论做【静态审核】（只读 + 判定），
不运行、不烟测、不修改任何文件。

【硬约束】
1. 只读：允许读取 C:/Users/32493/Desktop/data_creation/QCNN/ 下的 *.py、*.md、results/**.json。
   禁止读取其他仓库、禁止访问网络。
2. 禁止执行：不得运行 python、pytest、kernel_compare.py、任何训练/构造数据/绘图脚本，
   不得运行 git 命令以外的任何程序。你不得写任何文件。
   （唯一允许的输出：把报告文本返回给我；或由我指定一个路径写入——默认不写。）
3. 每条结论必须带证据：`文件:行号` 或 JSON 路径 + 实际值（如 `n80.by_learner.feature_ridge.8.flag`）。
   禁止“我觉得”、“大概”。没有证据就写 UNSURE。
4. 三态判定：PASS（声明与证据一致）/ FAIL（不一致，给出反例）/ UNSURE（材料不足以判定）。
   不要为了让结论好看而凑 PASS。
5. 必须写「反方观点」：作者最可能怎么反驳你，以及这个反驳是否成立。
6. 不做价值判断（不评“值不值得发表”），只核“数字/口径/措辞是否与证据一致”。
7. 输出用中文，按 FINDINGS_TEMPLATE.md 的结构。

【判定尺度】
- 涉及数字：必须能从 JSON 或代码复现出同样的数（可心算，不得跑脚本）。
- 涉及口径：看是否在文档里写死（哪一档、哪个 Gtr、哪个聚合层）。
- 涉及范围：看文案有没有把“某档/某臂”说成“普遍”。

【写完后传到 GitHub】报告必须有且只有一份去向（二选一，由你在任务里指定）：
A. 作为评论发回产生本次任务的 GitHub issue：
   gh issue comment <issue编号> --repo shuixingai/ssh-hubbard-machine-learning --body-file findings_Q-xx.md
B. 保存为本地 md 文件（QCNN/reviews/QCNN-issues/findings/findings_Q-xx.md），再由人发回 issue。
本地文件可在 QCNN/reviews/QCNN-issues/findings/ 下用 Write 新建；不要新建分支/提交/推送，
除非你在任务里明确写了“允许写回并 push”。

---

## §1 Q-01 —— N80 的 `total_train_measurements` 换算式与单位

```text
按 §0 通用契约，审核 issue「Q-01」（见 Q-01_n80_total_train_measurements.md）。

你要判的核心只有一句：
  kernel_compare.py 里 `total_train_measurements` 的换算式，与“训练组数 n_train_groups”“训练样本数 n_train_samples”
  的单位是否一致；`C(n_train,2)*swap_shots` 里的 n_train 取的是样本数还是组数；两者差几倍。

必读证据：
- kernel_compare.py:430-441（docstring 公式）、462（n_train 取值）、489-500（两个分支的赋值与公式）
- kernel_compare.py:340（cell 的 n_train_samples 字段）
- results/qcnn11_formal_g002_jitter03/qcnn11_compare_3x3_s17_20261228_154633.json
  的 n80.by_learner.fidelity_kernel_svm_swap.8.{n80,total_train_measurements}；
  results/qcnn11_formal_g002_jitter03_xrow_hi/qcnn11_compare_3x3_s17_20261228_224322.json
  的 n80.by_learner.feature_ridge.8.{n80,total_train_measurements}、classic_cnn.8 同字段；
  cells[*].n_train_samples（Gtr=8 应为 16）。
- QCNN11_compare_g002_jitter03_交叉对照_总表.md 第 50 行附近的换算文字。

输出：按 FINDINGS_TEMPLATE.md 写报告，文件名建议 `findings_Q-01.md`。
```

## §2 Q-02 —— N80 边界 flag 的下游误读

```text
按 §0 通用契约，审核 issue「Q-02」（见 Q-02_n80_boundary_flags.md）。

核心判断：证明 `not_reached` 与 `at_or_below_min_grid` 在三种档里各落在谁头上，
并检查下游文档（总表 §2、README 主表、g002 结果档）有没有把 `not_reached` 写成“达不到”
而其实它只是“网格不够细/最大点才擦线”。

必读证据：
- kernel_compare.py:393-428（flag 的四个取值与判据）
- 三份正式档 json 的 n80.by_learner.*.{2,4,8}.{flag,n80}
- QCNN11_compare_g002_jitter03_交叉对照_总表.md §2（含其上下 30 行）
- README.md 主表第 10-16 行

重点核对以下事实（可直接引用，但要自己确认）：
- xrow_hi 档：classic_cnn.8 与 feature_ridge.8 是 interpolated；qcnn_pooling.8 是 not_reached（accuracy 0.796875，离 0.8 差 0.003125，16 测试样本下不足一个样本）；
- d7 档：classic_cnn.8 / feature_ridge.8 是 at_or_below_min_grid（唯一网格点 4096 就过线），其 N80 值被写成 4096.0，这是“<=4096”的意思、不是插值结果；
- 同一 qcnn_pooling.8，为什么在 xrow_hi 是 not_reached、在 d7 也是 not_reached，而文档却写“未达（0.797）”。

输出文件名建议 `findings_Q-02.md`。
```

## §3 Q-03 —— 聚合口径冲突（逐点 4-seed 均值 vs 跨 Gtr 的 cell 均值）

```text
按 §0 通用契约，审核 issue「Q-03」（见 Q-03_aggregation_convention.md）。

核心判断：同一批 JSON 的同一组数，被两种聚合层写成了两套数字；文档是否标注了用的是哪一层，
是否出现“并列比较两个不同口径的数”。

必读证据：
- QCNN11_compare_g002_jitter03_交叉对照_总表.md §1 的两张表（xrow 表、并排表）
- QCNN11_compare_g002_jitter03_结果.md 第 20-30 行（每个 (shots,Gtr) 4 seeds）
- results/qcnn11_formal_g002_jitter03_xrow_hi/*.json（cells 96 个 -> 这里 36 个；注意统计 cells 数量）
  的 cells[*].learners.<name>.accuracy 与 cells[*].n_train_groups、shots_per_axis_per_sample
- kernel_compare.py:595-600（points 是 _aggregate(同一点的全部 seed) 的结果）
- 输出文件中 learners.<name>.accuracy 在 points 层是 {mean,std}，在 cells 层是标量——两者不能混读。

关键数（自己复算，不得照抄）：
- 4096 shots 档、Gtr=2/4/8 平均（12 cells）：ridge 0.7135 / cnn 0.7240 / qcnn 0.7240 / rbf 0.7604 / knn 0.7448
- 4096 shots 档、只 Gtr=8（4 cells）：ridge 0.8125 / cnn 0.8438 / qcnn 0.7969 / rbf 0.7656 / knn 0.7656
- 总表 §1 的 xrow 表用哪一套？README 主表用哪一套？结果档用哪一套？
- 两套数在“无架构排序”那句里是否被混用（例如说 cnn 0.72 与 qcnn 0.80 比）。

输出文件名建议 `findings_Q-03.md`。
```

## §4 Q-04 —— “差 ≤1σ、无架构排序”的统计依据

```text
按 §0 通用契约，审核 issue「Q-04」（见 Q-04_architecture_ordering_stat.md）。

核心判断：`_aggregate` 的 std 是 population std（ddof=0）还是样本 std（ddof=1）；
跨 Gtr 混算时 std 含不含 Gtr 变动；leaner 间比较用的“1σ”是哪条 σ；
n=4（每 (shots,Gtr)）时“差 ≤1σ”的措辞是否成立。

必读证据：
- kernel_compare.py:375-389（_aggregate: np.std(vals, ddof=0)）
- results/qcnn11_formal_g002_jitter03_xrow_hi/*.json 的 cells（4 seeds，按 shots/Gtr 分组）
- README.md:21 与 QCNN11_compare_g002_jitter03_交叉对照_总表.md §1 的两处“差 ≤1σ/无排序”
- 你只可做算术（手算/表格），不得运行脚本。

重点核对：
- 4096/Gtr8 五个学习器两两差值 vs 各自 std 的实际倍数；
- “差 ≤1σ”如果指的是“组间差 ≤ 组内 std”，这里哪个 σ 才恰当；
- d7 里 equivariant 0.641 / nonlocal 0.609（Gtr8）与 qcnn 0.797、cnn 0.844 的差是几 σ（这决定“D7 无收益”这句成不成立）。

输出文件名建议 `findings_Q-04.md`。
```
