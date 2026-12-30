# 审核 prompt 集（静态、不烟测）—— 第二轮模板

> 用法：把 **§0 通用契约** 全文 + 下方对应条目的 prompt 整段，作为一个 prompt 交给另一个 AI。
> 审核者只读文件，不执行任何 QCNN 脚本。
> 首轮（issue #1）已完成，结论见 `ISSUES.md` 与 `findings/findings_issue-1.md`；
> 本文件只保留发起**新一轮**审核要用的模板。

---

## §0 通用契约（每条都先贴这一段）

```text
你是独立审核者。任务：对一个已写成文档/JSON 的研究结论做【静态审核】（只读 + 判定），
不运行、不烟测、不修改任何文件。

【硬约束】
1. 只读：允许读取仓库 QCNN/ 下的 *.py、*.md、results/**.json。禁止访问网络。
2. 禁止执行：不得运行 python、pytest、kernel_compare.py、任何训练/构造数据/绘图脚本。
   你不得写任何文件（唯一允许的输出：把报告文本返回或 comment 到 issue）。
3. 每条结论必须带证据：`文件:行号` 或 JSON 路径 + 实际值。禁止“我觉得”、“大概”。
   没有证据就写 UNSURE。
4. 三态判定：PASS（声明与证据一致）/ FAIL（不一致，给出反例）/ UNSURE（材料不足以判定）。
5. 必须写「反方观点」：作者最可能怎么反驳你，以及这个反驳是否成立。
6. 不做价值判断，只核“数字/口径/措辞是否与证据一致”。
7. 输出用中文，按 FINDINGS_TEMPLATE.md 的结构。

【判定尺度】
- 涉及数字：必须能从 JSON 或代码复现出同样的数（可心算，不得跑脚本）。
- 涉及口径：看是否在文档里写死（哪一档、哪个 Gtr、哪个聚合层）。
- 涉及范围：看文案有没有把“某档/某臂”说成“普遍”。

【写完后传到 GitHub】
A. 作为评论发回产生本次任务的 GitHub issue：
   gh issue comment <issue编号> --repo shuixingai/ssh-hubbard-machine-learning --body-file findings.md
B. 保存为本地 md（QCNN/reviews/QCNN-issues/findings/findings_issue-<N>.md），再由人发回 issue。
不要新建分支/提交/推送，除非任务里明确写了“允许写回并 push”。
```

---

## R-01 —— 投影方向：改回论文基态后，xrow 特征与分类结果是否还在

```text
按 §0 通用契约审核「R-01」（背景见 findings/findings_issue-1.md 的 F1）。

核心问题：当前 build_isoTNS_state 的 ph/pv 投影（diagnose_input.py:187-199）与论文附录 F 的
B_p|ψ>=0 不相容；如果把投影改成论文的环面基态（或改回开边界），对 xrow 特征与分类准确率
有什么可预期的后果？只做静态推理 + 手算，不重跑。

必读证据：
- diagnose_input.py:142-235（W(g)、build_isoTNS_state、xrow_shots）
- QCNN14/QCNN11 结论文档中的 xrow 特征臂定义
- 论文 arXiv:2312.05079 附录 F 的 F1/F2/F13（如可读）

输出：findings_issue-<N>.md，按 FINDINGS_TEMPLATE.md。
```

## R-02 —— logit 阈值：`score >= 0.5` 用在 logit 上

```text
按 §0 通用契约审核「R-02」（背景见 findings_issue-1.md 的 F3）。

核心问题：pilot_run.py:66-68 的 _accuracy 以 scores >= 0.5 判正类，但四个网络用
BCEWithLogitsLoss 训练、返回 logit（learning_baselines.py:123-155、equivariant_qcnn.py:135-158,247-269）。
请判断：(a) 原意更像 50% 概率还是 0.6225 概率；(b) 若改成 logit >= 0，哪些既有数字会动、方向如何；
(c) 岭回归/SVM/kNN 输出语义不同，为什么不能全局改共用函数。

必读证据：
- pilot_run.py:66-68
- learning_baselines.py:123-155、equivariant_qcnn.py:135-158,247-269
- kernel_compare.py:210-227（分数传给 _accuracy 的路径）

输出：findings_issue-<N>.md，按 FINDINGS_TEMPLATE.md。不得重训，只做静态推理 + 算术。
```

## R-03 —— 三轴协议 vs 单轴口径的 1/25 表述

```text
按 §0 通用契约审核「R-03」（背景见 findings_issue-1.md 的 F2）。

核心问题：README 的 1/25 用的是特征端 n_train*3*n80（三轴 X/Y/Z 各测一遍），而 xrow 只用 X 轴；
请核对：单轴口径下 swap 与特征端的比是多少、文档哪一句需要限定语。

必读证据：
- efficiency_run.py:234-281（xrow 只用 X 轴）
- kernel_compare.py:493-500（n_train*3*n80）
- README.md、QCNN11_compare_g002_jitter03_交叉对照_总表.md 的 1/25 句

输出：findings_issue-<N>.md，按 FINDINGS_TEMPLATE.md。
```

## R-04 —— `toric_sector.py` 与论文附录 F 的算符约定

```text
按 §0 通用契约审核「R-04」。

核心问题：仓库 toric_sector.py 用的是「顶点 X / 方格 Z」，论文附录 F 用的是「顶点 Z / 方格 X」；
两种约定都可用，但请核对切换约定时逻辑环、测量算符、标签是否一致，是否有一处混用。

必读证据：
- toric_sector.py:41-73（约定与逻辑环）
- diagnose_input.py:158-199（W(g) 的基底与 ph/pv 投影）
- issue #1 §1 尾

输出：findings_issue-<N>.md，按 FINDINGS_TEMPLATE.md。
```

---

## 旧待排期（Q-05…Q-12，首轮未覆盖，仍是 OPEN）

下表只列一句话；需要时按上面的 §0 + 同样的格式展开成 prompt：

| ID | 一句话 | 证据入口 |
|---|---|---|
| Q-05 | `signed_accuracy` 与 `pilot_run._accuracy`（`>=0.5`）的历史口径差，能否跨档比较 | `pilot_run.py:66-68`；`memory/progress.md` 的历史判决 |
| Q-06 | 特征臂公平性：xrow 非局域诊断臂，`local` 臂对照为什么不做 | `efficiency_run.py`；`README.md` 边界段 |
| Q-07 | jitter 0.3 下组内近同质（within≈0.9999）对核方法与特征端的含义 | `results/qcnn11_formal_g002_jitter03*` |
| Q-08 | 各学习器 `n_parameters` 统计口径不同源（97/205 vs 88/289 vs 54 vs 825/864） | 各 `.py` 的 `n_parameters` |
| Q-09 | 无监督侧 `0.90/0.73` vs `0.77/0.29` 的输入不同是否可比 | `results/.../clustering` |
| Q-10 | `cache_entries`（20/28/12）的缓存 key 是否覆盖所有影响结果的维度 | `efficiency_run.py` cache key |
| Q-11 | D7（等变/非局域）负结果的边界（只测了 4096 一档） | `results/qcnn11_formal_g002_jitter03_d7` |
| Q-12 | 结论保留：exact=oracle、histogram=退化、1/25 只算测量次数 | `README.md` 边界段 |
