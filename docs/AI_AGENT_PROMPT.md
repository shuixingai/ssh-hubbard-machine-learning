# AI Agent Hand-off Prompt: Static Audit Only (QCNN)

**Why this exists.**
The QCNN pilot (QCNN-0 → QCNN-11) produced frozen result JSONs and conclusion docs. Re-running the
pipeline on another machine is neither possible nor safe (hours of training per sweep; joblib core
detection warnings; cached datasets). So this repository ships a **minimal, non-computational audit**
that any AI agent can run in minutes: read-only inspection plus the static review package in
`QCNN/reviews/QCNN-issues/`.

**How to use it.**
- Open a new GitHub issue and choose the template `AI agent static audit (no compute)` — the prompt
  is preloaded in the issue body. Paste the issue into your agent.
- Or paste the English or Chinese prompt below into any agent that has the repository checked out.
- The deep-dive issue set (R-01 … R-04, Q-05 … Q-12) lives in `QCNN/reviews/QCNN-issues/` (`ISSUES.md` has the
  table; `PROMPTS.md` has per-issue prompts; `FINDINGS_TEMPLATE.md` is the report format).

> **Scope note.** This prompt audits the **QCNN pilot subdirectory** (`QCNN/`) only. The rest of
> `data_creation/` (A route, DMRG, DQMC, historical ML tracks) is out of scope — do not audit it.

---

## Prompt (English): copy from here

```text
You are auditing a public research-code repository (SSH-Hubbard ML / QCNN mechanism pilot) for a
methodology note on measurement budgets. Repository: ssh-hubbard-machine-learning.
You must perform ONLY static, read-only checks. The numerical pipeline was run offline; a
cross-machine smoke test is impossible and must NOT be attempted.

Scope: ONLY the QCNN pilot subdirectory `QCNN/` in this repository. Do not audit the rest of the
repository (A route, dmrg/, aa_ssh/, SmoQyDQMC/, etc.).

Context you need:
- The QCNN pilot compares a shot-based swap-test fidelity kernel against finite-shot feature
  learners (ridge / classic CNN / pooling QCNN / equivariant QCNN / nonlocal QCNN / RBF-SVM / kNN)
  plus unsupervised k-means, on isoTNS states W(g) on a 3x3 PBC lattice with the SET sign label at
  |g| = 0.02 and 30% per-pair g jitter, xrow feature arm, 4 seeds, 16 test samples.
- Frozen evidence JSONs are under QCNN/results/ (e.g. qcnn11_formal_g002_jitter03/,
  ..._xrow_hi/, ..._d7/); conclusion docs are QCNN/README.md, the QCNN11_* markdown tables and
  QCNN10_sign_xrow_收尾对照.md; the full verdict history is QCNN/memory/progress.md.
- The review package is QCNN/reviews/QCNN-issues/ (ISSUES.md, PROMPTS.md, FINDINGS_TEMPLATE.md,
  R-01..R-04, Q-05..Q-12 md). Those open items are the main audit targets (R-01..R-04 come from the first round, issue #1).
- Known boundaries already encoded in the docs: exact fidelity kernel = statevector oracle (not a
  fair baseline); histogram kernel = degenerate estimator (2^18 bins); the xrow arm is a nonlocal
  diagnostic arm, not a fairness claim; the 1/25 budget ratio is measurement-count only (policy
  including the two-state and 36-qubit SWAP circuit overhead is NOT included); 4x4 is out of scope.

Allowed actions:
1. Read QCNN/README.md, QCNN/memory/progress.md, the QCNN11_* / QCNN10_* markdown files,
   QCNN/reviews/QCNN-issues/*.md, QCNN/*.py (read-only), and QCNN/results/**.json.
2. Read-only JSON inspection (e.g. printing selected fields) is allowed; it must not import or
   execute any file under QCNN/*.py.
3. Optional: read-only `git status` / `git log` inspection.

Forbidden:
- Do NOT run any script under QCNN/ (kernel_compare.py, efficiency_run.py, compare_run.py,
  pilot_run.py, diagnose_input.py, quantum_kernel_tools.py, learning_baselines.py, etc.).
  Do NOT run pytest, do NOT train, do NOT construct datasets, do NOT plot.
- Do NOT install packages (no pip/conda), do NOT download anything, do NOT write or delete files,
  do NOT commit or push. Return the report as text only.
- Do NOT try to reproduce, recompute, or "fix" numerical values. If you believe something is
  wrong, report file:line (or JSON path + value) with expected vs observed, and stop.

Return exactly this structure (see QCNN/reviews/QCNN-issues/FINDINGS_TEMPLATE.md):
1. Verdict: PASS / FAIL / NEEDS-HUMAN
2. Findings, one entry per issue (R-01..R-04, Q-05..Q-12), each with: judgement (PASS/FAIL/UNSURE),
   evidence (file:line or JSON path + value), minimal fix suggestion
3. Discrepancies (if any): file:line, expected vs observed
4. Explicit list of what you did NOT run (scripts, training, tests, installs)
5. Short summary (<= 10 lines) of what the QCNN pilot contains and any follow-up question for
   the human maintainer

Report delivery (upload to GitHub) — the report is NOT finished until it is on GitHub:
- Post the whole report as a comment on the GitHub issue that started this task, e.g.
  `gh issue comment <issue-number> --repo shuixingai/ssh-hubbard-machine-learning --body-file findings_issue-<N>.md`.
- If you have no `gh`/GitHub access, save it locally to
  `QCNN/reviews/QCNN-issues/findings/findings_issue-<N>.md` and tell the human to paste it into the issue.
- Then set the matching row in `QCNN/reviews/QCNN-issues/ISSUES.md` from OPEN to REVIEWED and
  add one line to `QCNN/memory/progress.md` (human commits these, unless the human explicitly
  allowed write-back and push in the issue text).
- Do NOT create branches, commits, or pushes on your own; the GitHub issue comment is the
  required upload.
```

## 中文提示词：从这里复制

```text
你在审查一个公开研究代码仓库（SSH-Hubbard 机器学习 / QCNN 机制 pilot）里的一个子目录，
主题是“测量受限任务上的预算排序”。仓库：ssh-hubbard-machine-learning。
只做静态、只读检查。数值流程是在作者本机离线跑的，跨机器冒烟测试不可能，也不要尝试。

范围：只审仓库里的 `QCNN/` 子目录。不要审仓库其它部分（A 路线、dmrg/、aa_ssh/、SmoQyDQMC/ 等）。

你需要知道的背景：
- QCNN pilot 对比 shot-based swap-test 保真度核与有限 shot 特征学习器（ridge / classic CNN /
  pooling QCNN / equivariant QCNN / nonlocal QCNN / RBF-SVM / kNN）以及无监督 k-means：
  isoTNS 态 W(g)、3x3 PBC、SET sign 标签、|g| = 0.02、每对 30% g 抖动、xrow 特征臂、
  4 seeds、16 个测试样本。
- 冻结证据在 QCNN/results/（如 qcnn11_formal_g002_jitter03/、..._xrow_hi/、..._d7/）；
  结论文档是 QCNN/README.md、QCNN11_* 表格与 QCNN10_sign_xrow_收尾对照.md；
  完整判决史在 QCNN/memory/progress.md。
- 审核包在 QCNN/reviews/QCNN-issues/（ISSUES.md、PROMPTS.md、FINDINGS_TEMPLATE.md、R-01..R-04, Q-05..Q-12 md）；
  这些待审条目是主要审核对象（R-01..R-04 来自首轮 issue #1）。
- 文档里已写死的边界：exact 保真度核是 statevector oracle（不是公平基线）；histogram 核是退化估计器
  （2^18 bin）；xrow 臂是非局域诊断臂、不是公平优势声明；1/25 是“仅测量次数”口径
  （不含 2 份态与 36 比特 SWAP 电路开销）；4x4 不做规模扩展。

允许的操作：
1. 阅读 QCNN/README.md、QCNN/memory/progress.md、QCNN11_* / QCNN10_* 的 md、
   QCNN/reviews/QCNN-issues/*.md、QCNN/*.py（只读）、QCNN/results/**.json。
2. 可以只读查看 JSON 字段（打印选中字段），但不得 import 或执行 QCNN/*.py 任何文件。
3. 可选：只读查看 `git status` / `git log`。

禁止：
- 不要运行 QCNN/ 下任何脚本（kernel_compare.py、efficiency_run.py、compare_run.py、
  pilot_run.py、diagnose_input.py、quantum_kernel_tools.py、learning_baselines.py 等）；
  不要跑 pytest；不要训练；不要构造数据；不要画图。
- 不要 pip/conda 安装，不要下载，不要写或删文件，不要 commit/push。报告以文本返回。
- 不要试图复算或“修正”数值。若认为有误，给出 file:line（或 JSON 路径 + 值）、期望 vs 观察值，然后停止。

输出固定格式（模板见 QCNN/reviews/QCNN-issues/FINDINGS_TEMPLATE.md）：
1. 结论：PASS / FAIL / NEEDS-HUMAN
2. 发现：逐条 R-01..R-04, Q-05..Q-12，每条含判定（PASS/FAIL/UNSURE）、证据（file:line 或 JSON 路径 + 值）、最小修正建议
3. 差异列表（如有）：file:line、期望 vs 观察
4. 明确列出“没有运行”的内容（脚本、训练、测试、安装）
5. 不超过 10 行的 QCNN pilot 内容摘要 + 给维护者的问题（如有）

【写完后必须上传到 GitHub】报告没贴到 GitHub 等于没做完：
- 把整份报告作为评论发回发起本次任务的 GitHub issue：
  gh issue comment <issue编号> --repo shuixingai/ssh-hubbard-machine-learning --body-file findings_issue-<N>.md
- 若你拿不到 gh / GitHub 权限：把报告存到本地 QCNN/reviews/QCNN-issues/findings/findings_issue-<N>.md，
  并明确提示“请人把它粘到该 issue 的评论里”；
- 然后把 QCNN/reviews/QCNN-issues/ISSUES.md 对应行状态从 OPEN 改为 REVIEWED，并在
  QCNN/memory/progress.md 追加一行（由人提交；除非你在 issue 里明确写了“允许写回并 push”）；
- 不要自行新建分支/提交/push；GitHub issue 评论就是要求的上传方式。
```

---

## Human notes

- **Report goes back to GitHub.** The reviewer's report must be pasted back into the GitHub issue
  that produced it (as an issue comment — or filed by the agent with `gh issue comment`); use the
  checklist in `.github/ISSUE_TEMPLATE/agent-static-audit.md`.
- A local copy, if any, lives at `QCNN/reviews/QCNN-issues/findings/findings_issue-<N>.md`; the human
  commits that file (and any state change), not the agent.
- Issue status lives in `QCNN/reviews/QCNN-issues/ISSUES.md` (OPEN → REVIEWED → CLOSED).
- When a finding is accepted and a doc/code change lands, flip that row to CLOSED in `ISSUES.md`
  and append one line to `QCNN/memory/progress.md`.
- If the QCNN results are regenerated, the JSON paths and numbers quoted in the issue md files
  must be re-checked before the next audit round.
