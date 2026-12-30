# Agent instructions

If you are an AI coding agent opening this repository:

1. This repository is a research-code collection; for audit purposes, **the QCNN pilot subdirectory
   `QCNN/`** is the only scope. The full numerical workflow was run offline on a separate machine;
   a cross-machine smoke test is not possible and must not be attempted.
2. Default mode is **static, read-only audit**. Do not run any script under `QCNN/`
   (`kernel_compare.py`, `efficiency_run.py`, `compare_run.py`, `pilot_run.py`,
   `diagnose_input.py`, `quantum_kernel_tools.py`, `learning_baselines.py`, …), do not train,
   do not construct datasets, do not plot, do not install packages.
3. Read `docs/AI_AGENT_PROMPT.md` and follow it. The review targets are the open items in
   `QCNN/reviews/QCNN-issues/` (`ISSUES.md`, `PROMPTS.md`, `FINDINGS_TEMPLATE.md`, `R-01`…`R-04`, `Q-05`…`Q-12`).
4. Do not modify files, do not commit or push unless the human explicitly asks for reproduction or
   code changes. Report any discrepancy with file and line references (or JSON path + value).
   When the audit is done, the report must be uploaded to GitHub: post it as a comment on the
   issue that started the task (`gh issue comment <number> --repo
   shuixingai/ssh-hubbard-machine-learning --body-file findings_issue-<N>.md`), or save it to
   `QCNN/reviews/QCNN-issues/findings/findings_issue-<N>.md` and tell the human to paste it into the
   issue if you have no GitHub access. Never create a branch or push on your own.
5. Do not audit the rest of `data_creation/` (A route, `dmrg/`, `aa_ssh/`, `SmoQyDQMC/`, …) unless
   the human explicitly asks; this file exists for the QCNN static audit only.
