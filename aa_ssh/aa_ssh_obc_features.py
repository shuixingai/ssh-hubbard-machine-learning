#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
aa_ssh_obc_features.py —— **Tier-1 特征提取器**：有限 OBC 系统的可观测特征（U = 0 精确）
=========================================================================================

**为什么 U = 0 可以只用 L×L 单粒子问题**（这一步是 Tier-1 MVP 的关键，省掉指数墙）
----------------------------------------------------------------------------------
`U = 0` 时半满自旋费米子的基态是**单粒子本征态的 Slater 行列式**（自旋上下各占最低
`L/2` 个）。于是基态的**一切**（关联矩阵、纠缠谱/熵、密度剖面、键序）都能从 `L×L`
矩阵精确算出，`L` 可以做到几百，**不需要** `C(L,L/2)²` 维的 Fock 空间。
已实测校验：`E_GS(QuSpin 多体) = 2 × Σ_{最低 L/2 个单粒子本征值}`，偏差 `1.6e-14`
（`--quspin-check`，需 quspin 环境）。

模型（与 `ssh_model.SSHModel.from_quasiperiodic` 同一套）
-------------------------------------------------------
    H = -v Σ_n (a†_n b_n + h.c.) - Σ_n w_n (b†_n a_{n+1} + h.c.)
    w_n = w (1 + λ cos(2π α n + φ))
site 约定 `2n → a_n`，`2n+1 → b_n`；键 `i`（连 `i, i+1`）幅度 `t_i`：
`t_{2n} = v`（胞内），`t_{2n+1} = w_n`（胞间）。

★ 特征/标签的**来源隔离**（硬约束 1）
-----------------------------------
* 标签 `ε_c` ← **转移矩阵 / 无穷 N** （`aa_ssh_lyap_engine.py`，PBC 味道的解析侧）
* 特征     ← **有限 OBC 系统的基态可观测**（本文件）
两者**只共享 `(v, w, λ, α, φ)` 坐标**，不共享任何数值。
⚠️ **`U = 0` 时两侧仍是同一个单粒子哈密顿量** ⇒ 这一层隔离**不完整**，
这是 Tier-1 的**已知弱点**，也正是"Tier-2 必须做 `U≠0`（DMRG）"的理由。
本文件**不**提供任何单粒子拓扑不变量（Zak / winding，硬约束 2）。

特征块（全部 L-无关，可直接跨 L 迁移）
------------------------------------
| 块 | 名称 | 内容 |
|---|---|---|
| **F1** | `spec` | 单粒子谱的**固定窗 DOS 直方图** + 带边 / Fermi 缝 / `min|E|` |
| **F2** | `ent` | 中间截断的 **Peschel 纠缠谱**（固定长度）+ 纠缠熵 `S_ent` |
| **F3** | `dens` | 密度剖面摘要（边缘占据、`IPR(⟨n⟩)`、键序交替、关联衰减）+ 自然轨道 IPR 直方图 |
| **F4** | `ipr` | ★ **oracle 块**：所有 `L` 个单粒子本征态的 IPR 直方图（原始 + `L·IPR` 标度） |

**F1–F3 是"合法"特征块**（体态 + 边界的有限尺寸可观测）；**F4 是 oracle 块**
（它本身就是有限尺寸局域化度量，与标签同源）——B2 baseline 要**分开**报，
否则会把"有限尺寸 IPR"误当成"热力学极限迁移率边可推断"。

API
---
    obc_hoppings(L, v, w, lam, alpha, phi)     -> (L-1,) 键幅度
    sp_ground_state(L, v, w, lam, alpha, phi)  -> dict(evals, evecs, C, Nocc)
    features(...)                              -> (names, x, blocks)  扁平特征向量
    feature_blocks()                           -> {block: [names]}  供切分/消融

用法
----
    python aa_ssh_obc_features.py --selftest          # 自检（默认 python 即可）
    python aa_ssh_obc_features.py --quspin-check      # 与 QuSpin 多体 ED 对账（需 quspin 环境）
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

from aa_ssh_lyap_engine import ALPHA_G, SQRT2_M1, w_seq          # noqa: E402

# ══════════════════════════════════════════════════════ 模型 / 基态

def obc_hoppings(L, v, w, lam, alpha, phi):
    """OBC 键幅度，长度 `L-1`（`t_{2n}=v` 胞内，`t_{2n+1}=w_n` 胞间）。"""
    ncell = L // 2
    wn = w * (1.0 + lam * np.cos(2.0 * np.pi * alpha * np.arange(ncell) + phi))
    t = np.empty(L - 1)
    t[0::2] = v
    t[1::2] = wn[: (L - 1) // 2]
    return t


def sp_hamiltonian(L, v, w, lam, alpha, phi):
    """`L×L` 实对称单粒子哈密顿量（OBC）。"""
    t = obc_hoppings(L, v, w, lam, alpha, phi)
    H = np.zeros((L, L))
    idx = np.arange(L - 1)
    H[idx, idx + 1] = -t
    H[idx + 1, idx] = -t
    return H


def sp_ground_state(L, v, w, lam, alpha, phi):
    """精确基态（Slater 行列式）所需的全部单粒子量。

    Returns
    -------
    dict
        evals : (L,)   升序单粒子本征值
        evecs : (L,L)  列 = 本征矢
        C     : (L,L)  单自旋关联矩阵 `⟨c†_i c_j⟩`（**投影算子**，秩 `L/2`）
        Nocc  : int    占据数 `L/2`
    """
    H = sp_hamiltonian(L, v, w, lam, alpha, phi)
    ev, V = np.linalg.eigh(H)
    Nocc = L // 2
    C = V[:, :Nocc] @ V[:, :Nocc].T
    return dict(evals=ev, evecs=V, C=C, Nocc=Nocc)


# ══════════════════════════════════════════════════════ 小块工具

def _hist(x, edges, weights=None):
    """直方图（可加权），返回 counts（已归一化到 sum=1 若给 weights=总量）。"""
    h, _ = np.histogram(x, bins=edges, weights=weights)
    return h.astype(float)


def _ipr(v):
    """归一化本征矢的逆参与比 `Σ|ψ|⁴`（`‖ψ‖=1`）。"""
    return float(np.sum(np.abs(v) ** 4))


def peschel(C_A):
    """Peschel 谱：子区关联矩阵的本征值（∈[0,1]），升序返回。"""
    z = np.linalg.eigvalsh(0.5 * (C_A + C_A.T))
    return np.clip(z, 0.0, 1.0)


def entanglement_entropy(z, tol=1e-14):
    """`S = -Σ [ζ ln ζ + (1−ζ) ln(1−ζ)]`（单自旋）。

    ★ 对 `ζ` 落在 `{0, 1}` 附近的模式**直接跳过**：`entanglement_entropy` 用
    `clip(ζ, 1e-300, 1-1e-12)` 会在**乘积态**（完全二聚化 `w=0`，`ζ ∈ {0,1}` 精确）
    上人为造出 ~1e-10 的假熵。跳过 tol 内的模式后，乘积态严格给 0。
    """
    z = np.clip(np.asarray(z, dtype=float), 0.0, 1.0)
    m = (z > tol) & (z < 1.0 - tol)
    zc = z[m]
    if zc.size == 0:
        return 0.0
    return float(-np.sum(zc * np.log(zc) + (1 - zc) * np.log(1 - zc)))


# ══════════════════════════════════════════════════════ 特征

# 固定窗 / 固定箱数 —— **跨 L 迁移的前提：箱定义不得依赖 L**
SPEC_LO, SPEC_HI, SPEC_BINS = -1.9, 1.9, 24
IPR_BINS = np.linspace(-3.0, 0.0, 16)          # log10(IPR)
IPR_L_BINS = np.linspace(-0.2, 1.8, 16)        # log10(L·IPR)
ENT_N = 12                                     # 纠缠谱保留的 level 数
NO_IPR_BINS = np.linspace(-2.5, 0.0, 13)       # 自然轨道 IPR 直方图


def features(L, v, w, lam, alpha, phi):
    """一个 `(L, v, w, λ, α, φ)` 点的扁平特征向量。

    Returns
    -------
    names : list[str]
    x : ndarray, shape (n_feat,)
    blocks : dict[str, list[int]]   块名 -> 该块在 x 中的下标列表
    """
    gs = sp_ground_state(L, v, w, lam, alpha, phi)
    ev, V, C = gs["evals"], gs["evecs"], gs["C"]
    Nocc = gs["Nocc"]
    names, xs = [], []
    blocks = {}

    def add(block, name, val):
        names.append(f"{block}.{name}")
        xs.append(float(val))
        blocks.setdefault(block, []).append(len(names) - 1)

    # ── F1 spec：单粒子谱 ────────────────────────────────────────────
    edges = np.linspace(SPEC_LO, SPEC_HI, SPEC_BINS + 1)
    h = _hist(ev, edges) / L                       # 归一化到每格点
    for i in range(SPEC_BINS):
        add("spec", f"dos{i:02d}", h[i])
    add("spec", "E_min", ev[0])
    add("spec", "E_max", ev[-1])
    add("spec", "E_fermi_lo", ev[Nocc - 1])
    add("spec", "E_fermi_hi", ev[Nocc])
    absE = np.abs(ev)
    k0 = int(np.argmin(absE))
    # ★ 下面几个量**跨 L 会跨好几个量级**（边缘零模 `min|E| ~ e^{−L/ξ}`、
    #   Fermi 缝、最小谱缝、`1/L` 标度的 IPR）。若直接用原值，训练集在 L=16、24 上
    #   标准化后，L=32、48 的测试值会成为极端外点 ⇒ 跨 L 必然崩（**实测崩到 R²=0**）。
    #   取 log10 是与 L 无关的**特征定义**（对所有 L 一视同仁，无泄漏）。
    add("spec", "log10_min_abs_E", np.log10(max(absE[k0], 1e-12)))
    add("spec", "log10_mindE", np.log10(max(float(np.min(np.diff(ev))), 1e-12)))

    # ── F2 ent：Peschel 纠缠谱 + 熵 ─────────────────────────────────
    mA = L // 2
    z = peschel(C[:mA, :mA])
    add("ent", "S_ent", entanglement_entropy(z))            # 单自旋
    # 取最靠近 1/2 的 ENT_N/2 个 + 两端的（ζ 与 1−ζ 成对 ⇒ 只用 ≥1/2 侧）
    zs = np.sort(z)[::-1]
    for i in range(ENT_N):
        val = zs[i] if i < zs.size else 0.0
        # ★ 取 log10：Peschel 本征值可以跨 1e-16…1 十几个量级（尤其小 ζ 由截断/能隙
        #   决定，跨 L 变化极猛）。直接放原值 ⇒ 训练尺寸上方差极小、测试尺寸上是
        #   极端外点，线性模型会被单个特征炸掉（实测跨 L 的 ridge R² = −1e15）。
        add("ent", f"log10_zeta{i:02d}", np.log10(max(val, 1e-30)))
    # ⚠️ 这里**不能**放 `Σζ`：(2) 已证明它恒等于 `L/4` ⇒ 它是一个**纯粹的 L 标签**，
    #    放进特征会让"跨 L"变成"从 L 直接读出答案"（或直接把测试集变成极端外点）。
    add("ent", "log10_z_min", np.log10(max(float(z.min()), 1e-30)))
    add("ent", "z_max", float(z.max()))

    # ── F3 dens：密度剖面 / 键序 / 关联衰减 / 自然轨道 ───────────────
    n_i = np.diag(C)                                        # 单自旋密度
    n_tot = 2.0 * n_i                                       # 双自旋
    w_edge = float(n_tot[:2].sum() + n_tot[-2:].sum())       # 边缘 2 个胞的占据
    nn = n_tot / max(n_tot.sum(), 1e-30)
    add("dens", "n_edge2", w_edge)
    # `Σ(⟨n⟩/Σ⟨n⟩)²` 本身 ~ 1/L ⇒ 乘 L 才是跨 L 可比量（~1 为均匀）
    add("dens", "n_ipr_x_L", float(L * np.sum(nn ** 2)))
    add("dens", "n_mid_avg", float(n_tot[L // 2 - 1:L // 2 + 1].mean()))
    # 键关联：⟨c†_i c_{i+1} + h.c.⟩（双自旋）+ 交错（dimerization）
    B = 2.0 * 2.0 * np.array([C[i, i + 1] for i in range(L - 1)])
    sgn = np.array([(-1.0) ** i for i in range(L - 1)])
    add("dens", "bond_mean", float(B.mean()))
    add("dens", "bond_alt", float((sgn * B).sum() / (L - 1)))     # δB
    add("dens", "bond_edge", float((B[0] + B[1] + B[-1] + B[-2]) / 4.0))
    # 关联衰减长度：对远尾 |C_{i,i+r}| 做过原点直线拟合
    rs, ys = [], []
    for r in range(2, L // 2):
        vals = np.array([abs(C[i, i + r]) for i in range(L - r)])
        m = vals[vals > 1e-12]
        if m.size:
            rs.append(r)
            ys.append(np.log(m.mean()))
    if len(rs) >= 3:
        A = np.polyfit(rs, ys, 1)
        add("dens", "corr_slope", float(A[0]))              # <0，越负越局域
        add("dens", "corr_icpt", float(A[1]))
    else:
        add("dens", "corr_slope", 0.0)
        add("dens", "corr_icpt", 0.0)
    # 自然轨道（C 的本征矢）的 IPR 直方图
    wC, VC = np.linalg.eigh(C)
    ipr_no = np.array([_ipr(VC[:, k]) for k in range(L)])
    hn = _hist(np.log10(np.clip(ipr_no, 1e-300, None)), NO_IPR_BINS) / L
    for i in range(NO_IPR_BINS.size - 1):
        add("dens", f"noipr{i:02d}", hn[i])

    # ── F4 ipr：★ oracle 块（有限尺寸局域化度量） ───────────────────
    ipr = np.array([_ipr(V[:, k]) for k in range(L)])
    hi = _hist(np.log10(np.clip(ipr, 1e-300, None)), IPR_BINS) / L
    for i in range(IPR_BINS.size - 1):
        add("ipr", f"ipr{i:02d}", hi[i])
    hL = _hist(np.log10(np.clip(L * ipr, 1e-300, None)), IPR_L_BINS) / L
    for i in range(IPR_L_BINS.size - 1):
        add("ipr", f"iprL{i:02d}", hL[i])
    add("ipr", "ipr_max", float(ipr.max()))
    add("ipr", "log10_ipr_min", np.log10(max(float(ipr.min()), 1e-30)))
    add("ipr", "log10_ipr_mean", np.log10(max(float(ipr.mean()), 1e-30)))

    return names, np.asarray(xs), blocks


# ══════════════════════════════════════════════════════ 自检

def _selftest():
    ok = True
    L, v, w = 16, 0.7, 1.0

    # ① 关联矩阵必须是秩 L/2 的**投影算子**
    gs = sp_ground_state(L, v, w, 0.5, ALPHA_G, 0.0)
    C = gs["C"]
    dev = float(np.abs(C @ C - C).max())
    print(f"① C 投影性   |C²−C|_max = {dev:.2e}  {'✅' if dev < 1e-12 else '❌'}")
    ok &= dev < 1e-12
    # 迹 = 粒子数（单自旋）= L/2
    tr = float(np.trace(C))
    print(f"   Tr C      = {tr:.12f}  （应为 L/2 = {L/2}）  "
          f"{'✅' if abs(tr - L/2) < 1e-10 else '❌'}")
    ok &= abs(tr - L / 2) < 1e-10

    # ② Peschel 求和规则 Σζ = ⟨N_A⟩ = L/4（半满、双自旋各半）
    z = peschel(C[: L // 2, : L // 2])
    sz = float(z.sum())
    print(f"② Σζ      = {sz:.12f}  （应为 Tr C_A = L/4 = {L/4}）  "
          f"{'✅' if abs(sz - L/4) < 1e-10 else '❌'}")
    ok &= abs(sz - L / 4) < 1e-10

    # ③ λ=0 均匀 SSH：带边必须收敛到 ±(v+w)（有限 L 下从内侧逼近）
    for LL in (16, 64, 256):
        e = sp_ground_state(LL, v, w, 0.0, ALPHA_G, 0.0)["evals"]
        print(f"③ L={LL:4d}  带边 [{e[0]:.6f}, {e[-1]:.6f}]  "
              f"精确 ±(v+w) = ±{v+w:.4f}   间隙(内) {v+w-e[-1]:.2e}")
    # ④ 完全二聚化 v=1,w=0：无胞间耦合 ⇒ 乘积态 ⇒ 纠缠熵 = 0
    L2 = 16
    t = np.zeros(L2 - 1)
    t[0::2] = 1.0                      # 只有胞内 v=1
    H = np.zeros((L2, L2))
    idx = np.arange(L2 - 1)
    H[idx, idx + 1] = -t
    H[idx + 1, idx] = -t
    ev2, V2 = np.linalg.eigh(H)
    C2 = V2[:, : L2 // 2] @ V2[:, : L2 // 2].T
    z2 = peschel(C2[: L2 // 2, : L2 // 2])
    S2 = entanglement_entropy(z2)
    print(f"④ 完全二聚化 (v=1,w=0)：S_ent = {S2:.2e}  （乘积态 ⇒ 应为 0）  "
          f"{'✅' if S2 < 1e-10 else '❌'}")
    ok &= S2 < 1e-10

    # ⑤ 临界均匀 SSH (v=w)：中心荷 c=1。**注意系数**：A = 开链的前 L/2 个格点，
    #    即**贴着边界**的半链 ⇒ S = (c/6) ln L + const（贴边情形），不是 c/3。
    #    （c/3 是"周期环 + 区间在体态"的系数；本项目第一次把这两者混了。）
    Ls = np.array([32, 64, 128, 256, 512])
    Ss = []
    for LL in Ls:
        g = sp_ground_state(LL, 1.0, 1.0, 0.0, ALPHA_G, 0.0)
        zz = peschel(g["C"][: LL // 2, : LL // 2])
        Ss.append(entanglement_entropy(zz))
    Ss = np.array(Ss)
    slope = np.polyfit(np.log(Ls), Ss, 1)[0]
    exp5 = 1.0 / 6.0
    print(f"⑤ 临界 SSH v=w：S 对 ln L 斜率 = {slope:.4f}  "
          f"（开链贴边半链 ⇒ c/6 = {exp5:.4f}）  "
          f"{'✅' if abs(slope - exp5) < 0.02 else '⚠️'}")
    ok &= abs(slope - exp5) < 0.03

    # ⑥ 特征向量形状 / 跨 L 一致性（必须能跨 L 迁移）
    n1, x1, b1 = features(16, v, w, 0.5, ALPHA_G, 0.0)
    n2, x2, b2 = features(48, v, w, 0.5, ALPHA_G, 0.0)
    same = (n1 == n2) and np.array_equal(x1.shape, x2.shape)
    print(f"⑥ 跨 L 特征向量：n_feat = {len(n1)}（L=16 与 L=48 名称/长度一致 "
          f"{'✅' if same else '❌'}）；有限性 {np.all(np.isfinite(x1))} "
          f"{'✅' if np.all(np.isfinite(x1)) else '❌'}")
    ok &= same and bool(np.all(np.isfinite(x1)))
    print(f"   块规模：{ {k: len(vv) for k, vv in b1.items()} }")
    return ok


def _quspin_check(L=8, v=0.7, w=1.0, lam=0.5, alpha=ALPHA_G, phi=0.0):
    """与 `ssh_model` 的 QuSpin 多体 ED 对账（需 quspin 环境）。

    校验三件事：
      ① `E_GS(多体) = 2 × Σ 最低 L/2 个单粒子本征值`
      ② 密度剖面 `diag(C)` 与 `⟨n_i⟩/2` 一致
      ③ 中间截断纠缠熵一致（多体 `ent_spectra` ↔ Peschel 公式）
    """
    import ssh_model as S                                   # noqa: N813
    gs = sp_ground_state(L, v, w, lam, alpha, phi)
    E_sp = 2.0 * float(gs["evals"][: L // 2].sum())
    m = S.SSHModel.from_quasiperiodic(L, v, w, lam, alpha, phi, U=0.0)
    E0, gsv = m.get_ground_state()
    print(f"① E_GS: 单粒子 2×Σ = {E_sp:.10f}   多体 ED = {E0:.10f}   差 "
          f"{abs(E_sp - E0):.2e}  {'✅' if abs(E_sp - E0) < 1e-9 else '❌'}")

    corr, _ = m.get_correlation_matrix(gsv)
    n_mb = np.diag(corr) / 2.0                      # 多体 corr 是双自旋和
    n_sp = np.diag(gs["C"])
    print(f"② 密度剖面 max|Δ| = {np.abs(n_mb - n_sp).max():.2e}  "
          f"{'✅' if np.abs(n_mb - n_sp).max() < 1e-9 else '❌'}")

    # ⚠️ 必须用**返回的 Schmidt 权重 λ²**（`s2`）算熵，**不能**用 `ent = -ln λ²`：
    #    `get_entanglement_spectrum` 会把不足 n_max 的部分**补零**，补零位置的
    #    `ent` 也补 0 ⇒ `exp(-0) = 1` 会凭空造出巨大的假熵。
    s2, _ = m.get_entanglement_spectrum(gsv, n_max=2 * (1 << L))
    s2 = s2[s2 > 1e-14]
    S_mb = float(-np.sum(s2 * np.log(s2)))
    z = peschel(gs["C"][: L // 2, : L // 2])
    S_sp = 2.0 * entanglement_entropy(z)            # 双自旋 = 2 × 单自旋
    dev3 = abs(S_mb - S_sp)
    print(f"③ 纠缠熵: 多体 = {S_mb:.10f}   Peschel×2 = {S_sp:.10f}   差 "
          f"{dev3:.2e}  {'✅' if dev3 < 1e-8 else '❌'}")
    print(f"   （多体 Schmidt 模式数（>1e-14）= {s2.size}；Peschel ζ 模式数（非 0/1）= "
          f"{int(((z > 1e-14) & (z < 1 - 1e-14)).sum())}）")
    return abs(E_sp - E0) < 1e-9 and np.abs(n_mb - n_sp).max() < 1e-9 and dev3 < 1e-8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--quspin-check", action="store_true")
    ap.add_argument("--L", type=int, default=8)
    args = ap.parse_args()
    if args.quspin_check:
        _quspin_check(L=args.L)
        return 0
    ok = _selftest()
    print("\n" + ("全部 ✅" if ok else "存在 ❌ —— 先修特征提取器再往下走"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
