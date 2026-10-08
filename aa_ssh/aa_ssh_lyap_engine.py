#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
aa_ssh_lyap_engine.py —— **共享引擎**：转移矩阵 Lyapunov + 两 N 标度判据 + 稳健分段
================================================================================

本文件**只放经过验证的引擎**，不放任何"结论"。所有 aa_ssh 下的脚本都应从这里导入，
避免"每个脚本各写一份判据"导致口径漂移（本项目已经踩过一次：`γ<TOL` 窗口法）。

模型（v22/v23 主线，**只调制胞间跃迁 w**）
----------------------------------------
    H = -v Σ_n (a†_n b_n + h.c.) - Σ_n w_n (b†_n a_{n+1} + h.c.)
    w_n = w (1 + λ cos(2π α n + φ))

两带形式（每个胞:  a_n 在左, b_n 在右）::

    E a_n = v b_n + w_{n-1} b_{n-1}
    E b_n = v a_n + w_n a_{n+1}

⇒ 转移矩阵（**det M_n = 1**，辛）::

    (a_{n+1}, b_n)^T = M_n (a_n, b_{n-1})^T
    M_n = [[ (E²-v²)/(v w_n),  -E w_{n-1}/(v w_n) ],
           [  E/v,             -w_{n-1}/v         ]]

判据（**已在 on-site AA 的精确结果上验证过**，见 aa_ssh_localization_verdict.py）
--------------------------------------------------------------------------------
对每个 E 比较两个 N 的 Lyapunov 指数::

    r(E) = γ(E, N₂) / γ(E, N₁)          N₂ = 4 N₁
    真扩展/临界: γ ~ c/N     ⇒ r ≈ 1/4
    真局域:      γ → const   ⇒ r ≈ 1
    判据: r < 0.35 ⇒ 'ext'

**为什么只用比值**：v1 用过绝对判据 `γ(E,N₂) < 3 ln(N₂)/N₂`。它会把**准周期系统的
临界/多重分形态**误判成局域——这类态可以在有限 N 下**幂律**增长 `N^β`
（`γ = β lnN/N`，比 `lnN/N` 大好几倍）。比值判据对 `c/N` 与 `β lnN/N` **都给**
`r ≈ (N₁/N₂)(lnN₂/lnN₁) ~ 1/4`（甚至更小），对局域态给 `r ≈ 1` ⇒ 干净分离。

**禁止**用 `γ(E) < TOL` 的**窗口边界**当判据：`γ(E)` 在有限 N 下于 TOL 附近乱跳，
会切出假碎片（实测段数 6–14）。见主文档 §8.5 第 18 行。

已验证的三把标尺（各脚本的 A 节应复跑，防代码腐化）
--------------------------------------------------
* on-site AA, `V > 2t` 全局域: **`min_E γ = ln(V/2t)`**（自对偶 ⇒ 精确）
* on-site AA, `V < 2t` 全扩展: `min_E γ ~ c/N`
* 均匀 SSH (`λ=0`): `γ(E) = arccosh(|E²-v²-w²| / (2 v w))`，**带内 γ = 0**

数值陷阱
--------
`λ → 1` 时黄金比下 `1 + λ cos(2παn)` 最小可达 ~1e-9（三距离定理）⇒ 转移矩阵条件数爆炸。
**扫描上限一律 ≤ 0.99。**

对外 API
--------
    lyap(E, seq, v, N)                 -> γ(E) 数组
    lyap_aa(E, seq, t, N)              -> on-site AA 的 γ(E)
    w_seq(N, w, lam, alpha, phi)       -> w_n 数组
    aa_seq(N, V, alpha, phi)           -> on-site 势 V_n 数组
    classify(E, seq, v, N1, N2)        -> (g1, g2, r, lab)
    robust_segments(EF, lab, min_run)  -> [(E_lo, E_hi), ...]（点数 ≥ min_run 的段）
    window_stats(EF, lab)              -> dict（lo/hi/cover/nseg/cover_pts，稳健口径）
    label_point(...)                   -> dict（一个 (λ,α,φ) 点的完整标签）
    check_aa_exact(...)                -> dict（A 节判据复核）

⚠ 本模块**不做 I/O**（不写日志、不读 argv）。日志由调用者负责。
"""

from __future__ import annotations

import numpy as np

# ── 常数 ──────────────────────────────────────────────────────────────
ALPHA_G = 0.6180339887498949        # 1/golden ratio
SQRT2_M1 = 0.4142135623730951       # sqrt(2) - 1
DEFAULT_THR = 0.35                  # 比值判据阈值（已验证）
DEFAULT_MIN_RUN = 3                 # 稳健段的最少网格点数（= 最窄可接受的扩展窗口）
LAM_MAX = 0.99                      # λ 扫描上限（数值陷阱）


# ══════════════════════════════════════════════════════ Lyapunov 引擎

def lyap(E, seq, v, N):
    """AA-SSH 的 Lyapunov 指数 γ(E)。

    Parameters
    ----------
    E : array_like
        能量网格（可以是负的；由于手征对称性 γ(E) = γ(−E)）。
    seq : array_like
        `w_n` 序列，长度 ≥ N。
    v : float
        均匀胞内跃迁。
    N : int
        转移矩阵步数。

    Returns
    -------
    gamma : ndarray, shape (len(E),)
        `(1/N) Σ_n ln‖Q_n‖`（每步做 QR 式归一化，数值稳定）。
    """
    E = np.asarray(E, dtype=float)
    nE = E.size
    Q = np.zeros((nE, 2, 2))
    Q[:, 0, 0] = 1.0
    Q[:, 1, 1] = 1.0
    M = np.empty((nE, 2, 2))
    acc = np.zeros(nE)
    E2 = E * E
    invv = 1.0 / v
    M[:, 1, 0] = E * invv
    for n in range(N):
        wn = seq[n]
        wm = seq[n - 1] if n > 0 else seq[0]
        iv = invv / wn
        M[:, 0, 0] = (E2 - v * v) * iv
        M[:, 0, 1] = -E * wm * iv
        M[:, 1, 1] = -wm * invv
        Q = np.matmul(M, Q)
        nrm = np.sqrt((Q * Q).sum(axis=(1, 2)))
        Q /= nrm[:, None, None]
        acc += np.log(nrm)
    return acc / N


def lyap_aa(E, seq, t, N):
    """on-site Aubry–André 的 Lyapunov 指数（对照用，答案已知）。

    `H = t Σ (c†c + h.c.) + V Σ cos(2παn) n_n`，`V_n = seq[n]`::

        (ψ_{n+1}, ψ_n)^T = [[(E - V_n)/t, -1], [1, 0]] (ψ_n, ψ_{n-1})^T

    `V > 2t` 时 **`min_E γ = ln(V/2t)` 是精确值**（自对偶）。
    """
    E = np.asarray(E, dtype=float)
    nE = E.size
    Q = np.zeros((nE, 2, 2))
    Q[:, 0, 0] = 1.0
    Q[:, 1, 1] = 1.0
    M = np.empty((nE, 2, 2))
    M[:, 0, 1] = -1.0
    M[:, 1, 0] = 1.0
    M[:, 1, 1] = 0.0
    acc = np.zeros(nE)
    for n in range(N):
        M[:, 0, 0] = (E - seq[n]) / t
        Q = np.matmul(M, Q)
        nrm = np.sqrt((Q * Q).sum(axis=(1, 2)))
        Q /= nrm[:, None, None]
        acc += np.log(nrm)
    return acc / N


def lyap_uniform_ssh(E, v, w):
    """均匀 SSH（λ=0）的**解析** γ(E)：`arccosh(|E²-v²-w²| / (2vw))`，带内为 0。"""
    E = np.asarray(E, dtype=float)
    x = np.abs(E * E - v * v - w * w) / (2.0 * v * w)
    return np.where(x > 1.0, np.arccosh(np.maximum(x, 1.0)), 0.0)


# ══════════════════════════════════════════════════════ 序列

def w_seq(N, w, lam, alpha, phi):
    """`w_n = w (1 + λ cos(2παn + φ))`, n = 0 … N−1。"""
    return w * (1.0 + lam * np.cos(2.0 * np.pi * alpha * np.arange(N) + phi))


def aa_seq(N, V, alpha, phi):
    """`V_n = V cos(2παn + φ)`, n = 0 … N−1。"""
    return V * np.cos(2.0 * np.pi * alpha * np.arange(N) + phi)


# ══════════════════════════════════════════════════════ 判据

def classify(E, seq, v, N1, N2, thr=DEFAULT_THR):
    """两 N 标度判据。

    Returns
    -------
    g1, g2 : ndarray
        `γ(E, N1)`, `γ(E, N2)`
    r : ndarray
        `g2 / g1`（`g1 == 0` 处取 1.0 = 保守判局域）
    lab : ndarray of str
        `'ext'` 或 `'loc'`
    """
    g1 = lyap(E, seq[:N1], v, N1)
    g2 = lyap(E, seq[:N2], v, N2)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(g1 > 0, g2 / np.maximum(g1, 1e-300), 1.0)
    # 只有两边都实质为零（数值下溢）时才认为是扩展（0/0 情形）
    tiny = (g1 < 1e-300) & (g2 < 1e-300)
    lab = np.where(tiny | (r < thr), "ext", "loc")
    return g1, g2, r, lab


# ══════════════════════════════════════════════════════ 分段（稳健口径）

def raw_segments(EF, lab):
    """`lab == 'ext'` 的**原始**连续段，返回 [(E_lo, E_hi), ...]（含端点网格值）。"""
    m = (lab == "ext")
    out = []
    i = 0
    n = m.size
    while i < n:
        if m[i]:
            j = i
            while j + 1 < n and m[j + 1]:
                j += 1
            out.append((float(EF[i]), float(EF[j])))
            i = j + 1
        else:
            i += 1
    return out


def robust_segments(EF, lab, min_run=DEFAULT_MIN_RUN):
    """只保留**网格点数 ≥ min_run** 的段（★ v2 的核心修正）。

    为什么必须这样：两 N 判据虽然干净，但在**极窄的窗口**上"真扩展"与
    "恰好 r 落到阈值以下"无法区分 ⇒ 单个孤立点（如实测出现过的 `[1.15,1.15]`）
    是伪点。`min_run=3` 要求窗口宽度 ≥ 2 个网格间距。

    代价（**必须写在报告里**）：真实但宽度 < `(min_run-1)·dE` 的扩展窗口会被丢掉。
    """
    return [(a, b) for (a, b) in raw_segments(EF, lab)
            if int(round((b - a) / (EF[1] - EF[0]))) + 1 >= int(min_run)]


def window_stats(EF, lab, min_run=DEFAULT_MIN_RUN):
    """稳健口径的窗口统计（**所有下游脚本必须用这个**）。

    Returns
    -------
    dict with
        segs      : [(lo, hi), ...]  稳健段（网格端点值）
        nseg      : 段数
        cover_pts : 扩展**网格点数**
        cover     : `cover_pts * dE`（近似总能量宽度）
        lo, hi    : 扩展区的整体下/上界（**取段中点**，无偏单点数，误差 ±dE/2）
        lo_lo, hi_lo : 同一量但取**网格端点的下侧**（保守）
        found     : 是否存在稳健扩展段

    ⚠️ **选统计量的坑（实测踩过）**：准周期系统的扩展集是 **Cantor 式分形**，所以
    `cover_pts` 随网格加密而**增长**（`≈ dE^{−D}`，`D` = 该集合的盒维数）——
    它**不是**分辨率无关量，**不能**直接跨不同 `nE` 比较。
    分辨率稳健的是：
      * `cover`（总能量宽度）—— 也随 `dE→0` 略降（小碎片被丢掉），但幅度小得多；
      * 或把 `cover_pts` 换算成盒维数 `D = ln(cover_pts)/ln(1/dE)`。
    跨 α 比较**必须**用 `cover`（或 `D`），**不要**用 `cover_pts` 的绝对值。
    """
    dE = float(EF[1] - EF[0])
    segs = robust_segments(EF, lab, min_run=min_run)
    if not segs:
        return dict(segs=[], nseg=0, cover_pts=0, cover=0.0,
                    lo=np.nan, hi=np.nan, lo_lo=np.nan, hi_lo=np.nan, found=False)
    lo_lo = min(s[0] for s in segs)
    hi_lo = max(s[1] for s in segs)
    cover_pts = 0
    for a, b in segs:
        cover_pts += int(round((b - a) / dE)) + 1
    return dict(
        segs=segs,
        nseg=len(segs),
        cover_pts=cover_pts,
        cover=cover_pts * dE,
        lo=lo_lo + 0.5 * dE,          # 段中点：无偏估计
        hi=hi_lo + 0.5 * dE,
        lo_lo=lo_lo,
        hi_lo=hi_lo,
        found=True,
    )


# ══════════════════════════════════════════════════════ 单点标签

def label_point(w, lam, alpha, phi, v, N1, N2, EF,
                thr=DEFAULT_THR, min_run=DEFAULT_MIN_RUN):
    """一个 `(λ, α, φ)` 点的完整标签。

    主标签 `eps_hi` = **迁移率边（上）**（扩展区上界，段中点口径，误差 ±dE/2）。
    辅助：`eps_lo`、`cover`、`cover_pts`、`nseg`、`gamma_min`、`m_ext`（是否存在扩展态）。
    """
    seq = w_seq(N2, w, lam, alpha, phi)
    g1, g2, r, lab = classify(EF, seq, v, N1, N2, thr=thr)
    st = window_stats(EF, lab, min_run=min_run)
    gmin = float(g2.min())
    return dict(
        lam=float(lam), alpha=float(alpha), phi=float(phi),
        eps_hi=st["hi"], eps_lo=st["lo"],
        eps_hi_lo=st["hi_lo"], eps_lo_lo=st["lo_lo"],
        cover_pts=st["cover_pts"],
        cover=st["cover"],
        box_dim=(float(np.log(max(st["cover_pts"], 1)) / np.log(1.0 / (EF[1] - EF[0])))
                 if st["cover_pts"] > 1 else 0.0),
        nseg=st["nseg"],
        segs=st["segs"],
        gamma_min=gmin,
        # 只在**局域相**才有意义的带心局域长度（扩展相里 γ_min ~ 1/N ⇒ ξ ~ N，不可用）
        xi_center=(1.0 / gmin) if gmin > 1e-9 else np.inf,
        m_ext=1 if st["found"] else 0,
        gm=float(w * (1.0 + np.sqrt(max(0.0, 1.0 - lam ** 2))) / 2.0),
        lam_topo=float(np.sqrt(max(0.0, 1.0 - (2.0 * v / w - 1.0) ** 2))),
    )


def lam_topo(v, w):
    """拓扑边界（闭式）：边缘零模存在 ⇔ `GM(w_n) > v` ⇔ `λ < λ_topo`，与 φ 无关。"""
    return float(np.sqrt(max(0.0, 1.0 - (2.0 * v / w - 1.0) ** 2)))


def gm_w(w, lam):
    """几何平均 `GM(w_n) = w(1+√(1−λ²))/2`（**与 α、φ 无关**）。"""
    return float(w * (1.0 + np.sqrt(max(0.0, 1.0 - lam ** 2))) / 2.0)


# ══════════════════════════════════════════════════════ A 节：判据复核

def check_aa_exact(N1, N2, nE, alpha=ALPHA_G, e_max=4.6):
    """A 节判据复核（on-site AA，答案精确已知）。

    Returns
    -------
    rows : list of dict(V, exact, gm1, gm2, dev, ok)
    ssh : dict(v, w, dev_max)   均匀 SSH λ=0 与解析 `arccosh` 的最大偏差（带内除外）
    """
    EF = np.linspace(0.0, e_max, nE)
    rows = []
    for V, t in ((1.0, 1.0), (2.5, 1.0)):
        s = aa_seq(N2, V, alpha, 0.0)
        gm1 = float(lyap_aa(EF, s[:N1], t, N1).min())
        gm2 = float(lyap_aa(EF, s[:N2], t, N2).min())
        exact = max(0.0, float(np.log(V / (2 * t))))
        rows.append(dict(V=V, t=t, exact=exact, gm1=gm1, gm2=gm2,
                         dev=abs(gm2 - exact), ok=abs(gm2 - exact) < 5e-3))
    # 均匀 SSH：带外必须复现 arccosh
    v, w = 0.7, 1.0
    E = np.linspace(0.0, 2.5, nE)
    gam = lyap(E, np.full(N2, w), v, N2)
    ana = lyap_uniform_ssh(E, v, w)
    band = (E > abs(v - w) + 0.05) & (E < v + w - 0.05)
    dev = float(np.abs(gam[~band] - ana[~band]).max())
    return rows, dict(v=v, w=w, dev_max=dev, ok=dev < 1e-3)
