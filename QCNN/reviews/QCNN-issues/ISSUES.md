# QCNN 机制 pilot —— 审核 issue 清单

> **这是什么**：把 QCNN-0 → QCNN-11 这条线里“其他人（或别的 AI）值得看一眼”的未决/易错问题，
> 整理成可逐条投 GitHub issue 的清单。每条配一份静态审核 prompt（见 `PROMPTS.md`），
> 审核者**只读、不跑**，产出一份 md 报告。
> **不是什么**：不是 bug 列表——大部分条目“可能是对的，但证据链没有写死”，审核的价值在于**定位与判定**。
>
> 生成日期：2026-12-29。范围：`data_creation/QCNN/` 内（代码、结果 JSON、结论 md、memory）。
> **本清单不涉及 `article/B`，不写任何论文 B 的内容**（按用户要求）。

## 怎么用

### 路线 A：让另一个 AI（如 Codex / Claude）跑完并写回 GitHub

1. 打开 https://github.com/shuixingai/ssh-hubbard-machine-learning/issues/new/choose ，选模板
   `AI agent static audit (no compute)`，填入标题并点 Create issue；
2. 把**新 issue 的网页链接**给它，附一句「按 issue 正文里的 prompt 做静态审核」——它读正文，
   只读检查仓库，不跑任何 QCNN 脚本；
3. 它必须**把报告作为评论发回这个 GitHub issue**（用它自己的 `gh issue comment <issue> --repo
   shuixingai/ssh-hubbard-machine-learning --body-file findings.md`，或你手动把文本粘回该 issue）；
   本地副本放 `QCNN/reviews/QCNN-issues/findings/findings_Q-xx.md`；
4. 报告回来后，把 `ISSUES.md` 总表对应行状态改为 `REVIEWED`，并在 `progress.md` 追加一行；
   若发现被接受并改了文档/代码，再改为 `CLOSED`。**上述存文件/建分支/提交/推送均由人来做**
   （agent 不改仓库），只有你在 issue 里明确写了“允许写回并 push”时才让它提交。

### 路线 B：人工 / 手贴 prompt

1. 看下表选一条 issue，打开对应的 `Q-xx_*.md`；
2. 把 `PROMPTS.md` 里「§0 通用契约」+ 该条 prompt 整段复制，交给另一个 AI（或人）；
3. 对方按要求返回一份报告 md（模板见 `FINDINGS_TEMPLATE.md`）；把报告贴到 GitHub issue
   的评论（或把它发回给你的对话），评审后决定是否改文档。

### GitHub issue 对应

- 新建页：`https://github.com/shuixingai/ssh-hubbard-machine-learning/issues/new/choose`，模板：
  `AI agent static audit (no compute)`（预置英文 prompt 全文 + 人核对 checklist）。
- 其余说明见 `docs/AI_AGENT_PROMPT.md` 的 Human notes；总表状态由人回写。

## 优先级与状态

**P1** = 影响正文/摘要数字或口径，先做；**P2** = 证据链与边界，其次；**P3** = 文档卫生。
状态：`OPEN`（未审）→ `REVIEWED`（有报告）→ `CLOSED`（已处理或判定无需改）。

| ID | 标题 | 类型 | 优先级 | 状态 | 材料入口 |
|---|---|---|---|---|---|
| Q-01 | N80 的 `total_train_measurements` 换算式与“训练组数 / 训练样本数”的单位混淆 | 口径 / 单位 | **P1** | OPEN | `kernel_compare.py:437-441, 493-500`；`total_train_measurements*` |
| Q-02 | N80 边界 flag：`not_reached` 与 `at_or_below_min_grid` 在下游是否被读成同一件事 | 口径 / 边界 | **P1** | OPEN | `kernel_compare.py:393-428`；`n80.by_learner.*.*.flag` |
| Q-03 | 聚合口径冲突：逐点 4-seed 均值 vs 跨 Gtr 的 cell 均值 | 数字一致性 | **P1** | OPEN | `QCNN11_compare_g002_jitter03_交叉对照_总表.md` §1；`QCNN11_compare_g002_jitter03_结果.md` §1；`results/.../*.json` |
| Q-04 | “差 ≤1σ、无架构排序”的统计依据 | 统计 / 措辞 | **P1** | OPEN | `kernel_compare.py:375-389`；`README.md:21` |

> 本轮只做 **P1 这 4 条**（用户指示“优先级先 4–6”）。P2/P3 的完整候选见本文末「待排期」；它们还没展开成单独的 md。

## 每条 issue md 的结构

`Q-xx_<slug>.md` 统一包含：

1. **问题陈述**（一句话）；
2. **可核查的声明**（作者当前写下的，带 `文件:行号`）；
3. **证据包**（该读哪些代码行 / 哪些 JSON 字段 / 哪些文档段）；
4. **判定规则**（`PASS` / `FAIL` / `UNSURE` 各自的判据，写死，不靠“感觉”）；
5. **已知事实**（本地预查到的、可当反例/参照的硬数据）；
6. **反方观点**（作者最可能的反驳）；
7. **交付要求**（报告 md 的路径与必填段）。

## 待排期（未展开成 md）

- Q-05 `signed_accuracy` 与 `pilot_run._accuracy`（`>=0.5` 阈值）的历史口径差，能否跨档比较；
- Q-06 特征臂公平性（xrow 非局域诊断臂，`local` 臂对照为什么不做）；
- Q-07 jitter 0.3 下组内近同质（within≈0.9999）对核方法与特征端的含义；
- Q-08 各学习器 `n_parameters` 统计口径不同源（97/205 vs 88/289 vs 54 vs 825/864）；
- Q-09 无监督侧 `0.90/0.73` vs `0.77/0.29` 的输入不同是否可比；
- Q-10 `cache_entries`（20/28/12）的缓存 key 是否覆盖所有影响结果的维度；
- Q-11 D7（等变/非局域）负结果的边界（只测了 4096 一档）；
- Q-12 结论保留：exact=oracle、histogram=退化、1/25 只算测量次数。

## 文件

| 文件 | 内容 |
|---|---|
| `ISSUES.md` | 本清单（总表、用法、结构、待排期） |
| `PROMPTS.md` | 通用审核契约 + 4 条可直接复制的 prompt |
| `FINDINGS_TEMPLATE.md` | 审核者报告模板（照抄结构，重命名保存） |
| `Q-01_n80_total_train_measurements.md` | issue 正文 + prompt |
| `Q-02_n80_boundary_flags.md` | 同上 |
| `Q-03_aggregation_convention.md` | 同上 |
| `Q-04_architecture_ordering_stat.md` | 同上 |
