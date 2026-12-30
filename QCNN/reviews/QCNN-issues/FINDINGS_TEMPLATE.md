# 审核报告：<ISSUE 编号> — <一句标题>

- 审核者：<谁 / 哪个模型>
- 日期：<YYYY-MM-DD>
- 仓库状态：<HEAD 短哈希；`git -C C:/Users/32493/Desktop/data_creation log --oneline -1`>
- issue 文件：`reviews/QCNN-issues/Q-xx_<slug>.md`
- 总体判定：**PASS / FAIL / UNSURE**（只能三选一，写在第一行）

> 规则：本报告只依据**静态证据**（代码行号、JSON 字段路径、文档行号）得出结论；
> **没有跑过任何 QCNN 脚本**。凡引用必须给 `文件:行号` 或 `JSON 路径 + 值`。
>
> **写好后要传到 GitHub**（审核者的交付物）：
> 1. 把本报告全文作为**评论发回**产生它的那个 GitHub issue
>    （`https://github.com/shuixingai/ssh-hubbard-machine-learning/issues/<编号>`）：
>    `gh issue comment <编号> --repo shuixingai/ssh-hubbard-machine-learning --body-file findings_issue-<N>.md`
>    （没有 `gh` 就由人把文本粘到该 issue 的评论框里）；
> 2. 本地另存一份到 `QCNN/reviews/QCNN-issues/findings/findings_issue-<N>.md`（文件名与 issue 编号一致）；
> 3. 修改 `ISSUES.md` 总表对应行：`OPEN` → `REVIEWED`，并在 `QCNN/memory/progress.md` 追加一行；
>    发现被接受并改了文档/代码后再改 `CLOSED`。
> 4. 不要自己新建仓库或分支去 push；本地文件由人提交。agent 不改仓库文件，除非人在 issue 里
>    明确写了“允许写回并 push”。

---

## 1. 复核清单（必填，逐条勾）

| # | 检查项（来自 issue 的「证据包」） | 结果 | 证据 |
|---|---|---|---|
| 1 | … | 一致 / 不一致 / 缺材料 | `file:Lx` 或值 |
| 2 | … | | |

## 2. 发现（按严重度）

### F1 <一句话>
- 类型：口径 / 单位 / 数字 / 措辞 / 边界
- 证据：`path:line` 或 `json.key = value`
- 判定：FAIL / 需修正 / 存疑
- 最小修正：<一句话；不要给大改方案>
- 依据的 issue 判据：#<哪一条>

### F2 …

## 3. 反方观点（必填）

作者的立场是：`…`
如果作者反驳，最可能的一句话是：`…`
——我如何回应：`…`（或：这个反驳成立，我撤回 F#）

## 4. 未解与建议的下一步

- 我无法判定的点（`UNSURE`）：
- 若要 100% 落锤，需要的最小额外材料（**不是**“跑一下脚本”，而是“补一行文档/一个字段”）：

## 5. 引用清单（必须能逐条点开）

1. `…:L…`
2. `…`
