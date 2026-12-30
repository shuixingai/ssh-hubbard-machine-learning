# QCNN 机制 pilot —— 审核 issue 清单（首轮已完成）

> **这是什么**：QCNN-0 → QCNN-11 这条线的静态审核**台账**。首轮审核由同学 Codex 完成
> （GitHub issue #1，2026-12-29），WorkBuddy 于 2026-12-30 在本机只读复核。
> **不是什么**：不是 bug 列表；保留旧条目只为查“当时问过什么、结论是什么”。
>
> 范围：`data_creation/QCNN/` 内（代码、结果 JSON、结论 md、memory）。**本清单不涉及 `article/B`。**

## 首轮审核：已完成（Codex）

- 入口：https://github.com/shuixingai/ssh-hubbard-machine-learning/issues/1
- 报告：`findings/findings_issue-1.md`（Codex 原文要点 + WorkBuddy 本机复核）
- 形态：issue 正文（不是 PR），无评论；审核者只做静态阅读 + 手算 + 算术核对，未跑 QCNN 脚本

### 首轮发现（摘要）

| ID | 发现 | 判定 | 证据入口 |
|---|---|---|---|
| F1 | 投影 `ph/pv` 与论文环面基态**不相容**：`build_isoTNS_state(3,3,g)` 支撑 256 个构型，2304/2304 次小方格翻转全部出界；投影前 `W(g)` 支撑 1024，翻转留在支撑内 = 0 | **FAIL** | `diagnose_input.py:187-199`；本机复算 |
| F2 | 约 25 倍的“分母”含三轴协议 ×3：xrow 只用 X 轴；单轴口径下 CNN 53,975 / ridge 60,177（约 swap 的 7.6 / 8.5 倍） | 需修正（口径） | `efficiency_run.py:234-281`；`kernel_compare.py:493-500` |
| F3 | 网络 `_accuracy` 用 `score >= 0.5` 判 **logit**（概率门槛 ≈0.6225） | 存疑（需确认意图） | `pilot_run.py:66-68`；`learning_baselines.py:123-155` |
| F4 | `at_or_below_min_grid` 的 4096 是**上界**不是下界（原 Q-02 稿写反） | 需修正 | `kernel_compare.py:393-428` |
| F5 | Q-04 文档里 0.0807 等 std 是 **ddof=1**（文档标 ddof=0）；CNN−kNN = 0.078 > 两者 std，“全部两两 ≤1σ”不成立 | 需修正（措辞） | `kernel_compare.py:375-389`；本机复算 |
| F6 | README 复现命令 xrow_hi / d7 两条缺 `--iso-g 0.02`（默认 0.1） | 需修正（一行） | `QCNN/README.md:33-38`；`kernel_compare.py:720` |
| F7 | 措辞三处：Gtr2 时 nonlocal > CNN；“两个变体均值均未超池化”需限定；swap8 非对角元 0.997 更接近全 1；结果档“约 3σ”混淆两种 σ | 需修正（措辞） | issue #1 §“另外三处” |

> 建议处理顺序（issue #1 原话）：① 先确认投影目的（改回论文基态重跑 / 改文档改任务命名）；
> ② 三轴采集 vs 单轴成本分开、确认网络阈值意图；③ 最后同步 README/总表/复现参数。

## 怎么用（发起新一轮审核）

### 路线 A：把 GitHub issue 链接交给另一个 AI（Codex / Claude）

1. 打开 https://github.com/shuixingai/ssh-hubbard-machine-learning/issues/new/choose ，选模板
   `AI agent static audit (no compute)`，填标题，点 Create issue；
2. 把新 issue 的网页链接发给它，附一句「按 issue 正文里的 prompt 做静态审核」；
3. 它读正文 → 只读检查仓库 → **把整份报告作为评论发回这个 issue**
   （`gh issue comment <编号> --repo shuixingai/ssh-hubbard-machine-learning --body-file findings.md`）；
   本地副本放 `QCNN/reviews/QCNN-issues/findings/findings_issue-<N>.md`；
4. 报告回来后，把本文件总表对应行改为 `REVIEWED`，`QCNN/memory/progress.md` 追加一行；
   发现被接受并改了文档/代码后再改 `CLOSED`。**存文件/建分支/提交/推送由人来做**，agent 不改仓库。

### 路线 B：人工 / 手贴 prompt

1. 从下面的「待审条目」里选一条；
2. 复制 `PROMPTS.md` 的「§0 通用契约」+ 该条 prompt 整段，交给另一个 AI（或人）；
3. 对方返回 `FINDINGS_TEMPLATE.md` 结构的报告；贴回 GitHub issue 评论或发回你的对话。

### 待审条目（首轮未覆盖 / 由首轮衍生）

| ID | 标题 | 来源 | 状态 | 备注 |
|---|---|---|---|---|
| R-01 | 投影方向：改回论文基态（`B_p|ψ⟩=0`）后，xrow 特征与分类结果是否还在 | F1 | OPEN | 需要作者先定性“改还是留” |
| R-02 | logit 阈值改 `logit >= 0`（或显式 0.6225）后各网络准确率变化 | F3 | OPEN | 有分数/标签时只需重评 |
| R-03 | 三轴协议 vs 单轴口径的 1/25 表述 | F2 | OPEN | 文档侧，改一句话 |
| R-04 | `toric_sector.py`（顶点 X / 方格 Z）与论文附录 F（顶点 Z / 方格 X）约定核对 | issue #1 §1 尾 | OPEN | 换约定时逻辑环/测量算符要一起核 |
| Q-05 | `signed_accuracy` 与 `pilot_run._accuracy`（`>=0.5`）的历史口径差，能否跨档比较 | 旧待排期 | OPEN | — |
| Q-06 | 特征臂公平性（xrow 非局域诊断臂，`local` 臂对照为什么不做） | 旧待排期 | OPEN | — |
| Q-07 | jitter 0.3 下组内近同质（within≈0.9999）对核方法与特征端的含义 | 旧待排期 | OPEN | — |
| Q-08 | 各学习器 `n_parameters` 统计口径不同源（97/205 vs 88/289 vs 54 vs 825/864） | 旧待排期 | OPEN | — |
| Q-09 | 无监督侧 `0.90/0.73` vs `0.77/0.29` 的输入不同是否可比 | 旧待排期 | OPEN | — |
| Q-10 | `cache_entries`（20/28/12）的缓存 key 是否覆盖所有影响结果的维度 | 旧待排期 | OPEN | — |
| Q-11 | D7（等变/非局域）负结果的边界（只测了 4096 一档） | 旧待排期 | OPEN | — |
| Q-12 | 结论保留：exact=oracle、histogram=退化、1/25 只算测量次数 | 旧待排期 | OPEN | — |

> 旧 4 条 P1（Q-01…Q-04）已由 issue #1 覆盖、其 md 已删除；原文可从 git 历史取回：
> `git log --oneline -- QCNN/reviews/QCNN-issues/Q-0*.md`。

## 文件

| 文件 | 内容 |
|---|---|
| `ISSUES.md` | 本清单（首轮结论、用法、待审条目） |
| `PROMPTS.md` | 通用审核契约 + 新一轮条目（R-01…R-04、Q-05…Q-12）的 prompt 模板 |
| `FINDINGS_TEMPLATE.md` | 审核报告模板（照抄结构，重命名保存） |
| `findings/findings_issue-1.md` | 首轮审核报告（issue #1 摘要 + WorkBuddy 本机复核） |
