---
name: AI agent static audit (no compute)
about: Hand-off prompt for another AI agent to run a read-only static audit of the QCNN pilot
title: "[agent-audit] static review of ssh-hubbard-machine-learning (QCNN pilot)"
labels: ''
assignees: ''
---

> Paste this whole issue into your AI agent. It is a **static, non-computational** audit prompt.
> Full instructions and the Chinese version are in `docs/AI_AGENT_PROMPT.md`.
> The issue set it refers to is `QCNN/reviews/QCNN-issues/` (`ISSUES.md`, `PROMPTS.md`,
> `FINDINGS_TEMPLATE.md`, `R-01` … `R-04`, `Q-05` … `Q-12`).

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
  diagnostic arm, not a fairness claim; the 1/25 budget ratio is measurement-count only (cost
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
```

**Where the report goes (upload to GitHub)**

- The agent posts its full report as a **comment on this issue** (e.g.
  `gh issue comment <number> --repo shuixingai/ssh-hubbard-machine-learning --body-file findings_issue-<N>.md`);
  if it has no GitHub access, it saves the report locally and the human pastes it into a comment here.
- A local copy, if kept, is `QCNN/reviews/QCNN-issues/findings/findings_issue-<N>.md` (committed by the human).
- The agent does not create branches or push; this issue comment is the required upload.

**Checklist for the reporting human**

- [ ] The agent only did read-only inspection (no script under `QCNN/` was executed)
- [ ] Review report posted as a comment on this issue (and/or in the review md)
- [ ] No training, dataset construction, plotting, or file modification was attempted
- [ ] The matching issue row in `QCNN/reviews/QCNN-issues/ISSUES.md` is moved to REVIEWED
      (and to CLOSED once the fix/decision lands)
