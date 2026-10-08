# `data_creation/nonherm/` —— 非厄米支线（**已后置，但结论有效**）

> **状态（2026-10-08）**：**前置准备已完成、排序已后置**。
> 后置的两条理由（不是"没意思"）：
> 1. **多体侧没有靶子**：非厄米破缺相没有平稳混态、复谱没有填态原则 ⇒ 没有"态"可当标签；
> 2. **非幺正 ⇒ 线路仿真需要 dilation**，代价直接翻倍。
>
> 完整评估（六次修订）：[`../非厄米方向_可行性评估_20260929.md`](../非厄米方向_可行性评估_20260929.md)

## 文件清单

| 脚本 | 作用 | 解释器 | 状态 |
|---|---|---|---|
| [`nh_ssh_gbz_check.py`](nh_ssh_gbz_check.py) | ★ **单粒子非厄米 SSH 独立核验（A–H 八组）**：GBZ 半径闭式（Eq.13 ⟷ Eq.15 两条独立推导互撞 `1.8e-15`）、非布洛赫缠绕数**四路**互撞、朴素 Bloch 负对照、`\|t₂\|<γ/2` 四相变点、`t₃≠0` 时非圆 GBZ、**SLS vs CS**、对撞 PRX 9, 041015 的 Eq.(52) 与附录 I 精确解 | **默认解释器**（纯 numpy/scipy） | ✅ A–H 全过 |
| [`nh_quspin_probe.py`](nh_quspin_probe.py) | 非厄米判定 **A–J**：QuSpin 非厄米能力（源码 + 逐元素）、`eigh`/`eigsh` **静默出错**、双正交与简并陷阱、规范自由度、`t₁=√(t₂²+γ²)` 复现 | ⚠️ **必须 `quspin_env`** | ✅ |

## 三条会影响写法（且已写进文档）的结论

1. **`σ_z H σ_z = −H` 是 SLS（子格对称），不是手征对称（CS）**。
   非厄米下二者不等价，且**分类结论不同**（误标 CS ⇒ 1D point gap 分类为 0；SLS 则是 `Z⊕Z`）。
2. **非厄米 1D 的分类群是 `Z` 不是 `Z₂`**（class A + SLS，1D line gap）。
   ⇒ **方案 B 的 Z₂ 标签不可移植到非厄米单粒子模型上**。
3. **"OBC 谱实" ≠ "无趋肤效应"**：本模型满足的是 Meden/Sim 式（有限 OBC 矩阵）赝厄密，
   而该文的"赝厄密"要求 `η` 与 `k` 无关——**我们不满足**。
   另：标签必须声明 **point gap / line gap**；OBC 谱为实 ⇒ **line gap** 是正确选择。

⚠️ 文献层面有两组结论**公开对立**（Meden 与 Sim 两家），精读报告见
`../非厄米方向_可行性评估_20260929.md` §4.7。

## 运行

```powershell
# 默认解释器即可
python data_creation/nonherm/nh_ssh_gbz_check.py

# 必须用 quspin_env（默认解释器的 QuSpin 会静默给错结果）
C:\Users\32493\miniconda3\envs\quspin_env\python.exe data_creation/nonherm/nh_quspin_probe.py
```
