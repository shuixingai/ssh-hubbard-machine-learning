#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
aa_ssh_tbc_audit.py —— **A3 审计**：环（TBC）路径在 2026-10-12 wrap 修正后的端到端验证
====================================================================================
背景（主文档 §3.3.12 A、§8.7 A3）：
  `ssh_model.py:221` 的 `w_boundary = wn[ncell]`（= `w_0`，`w_{N_cell-1}` 缺席，环上有接缝）
  已修为 `wn[ncell-1]`。修正**只**在那个小环矩阵上验证过 ⇒ 本脚本把**两个 TBC 消费方**
  都跑到端到端：

  ① `SSHModel.compute_sp_zak_phase()`（`:802-905`，纯 numpy）—— 单粒子 Zak 相位；
  ② `SSHModel.build_tbc_hamiltonian(theta)`（`:723-789`，QuSpin 多体）—— 扭边界哈密顿量。

审计内容（本文件默认模式，纯 numpy，**任何环境可跑**）：

  [T1] 实现自检：均匀 SSH 的 SP Zak 相位必须量子化到 0/π（w>v ⇒ π；w<v ⇒ 0）。
  [T2] `_tbc_hopping_amplitudes()`（上游）vs 独立构造的"完整周期环"逐键比对（应逐位相同）。
  [T3] 准周期环（有理逼近 α = p/N_cell）的 SP Zak 相位随 λ：
       预期在 `λ_topo = √(1−(2v/w−1)²) = 0.9165` 处从 π 翻到 0（**拓扑那一半是闭式的**）。
  [T4] 同一批点用**修正前的接缝口径**重算 ⇒ 量化差异（量化"修复动了什么"）。
  [T5] `--quspin`：多体扭边界哈密顿量在 U=0 半满时的 E_GS(θ) vs 单粒子 `−Σ|ε_i(θ)|`
       （**必须用 quspin 环境跑**：`C:\\Users\\32493\\miniconda3\\envs\\quspin_env\\python.exe`）。

结论（2026-10-13 实跑，见 `aa_ssh_tbc_audit_log.txt`）：
  [T1] ✅ 均匀 SSH：w>v ⇒ γ=π、w<v ⇒ γ=0（模 2π；上游 snap 正确）。
  [T2] ✅ 上游 `_tbc_hopping_amplitudes()` 与独立构造的**完整周期环**逐位相同（max|Δ|=0），
       环上胞间键数 = N_cell（旧口径是 `[w_0,…,w_{N-2},w_0]`）。
  [T3] ★★ **准周期环的 SP Zak 相位在 λ_topo = 0.916515 处精确翻转，且四个尺寸完全一致**：
       λ ≤ 0.9165 ⇒ γ/π = 1（机器精度）、λ ≥ 0.95 ⇒ γ/π = 0（≡0），
       N_cell = 9 / 17 / 25 / 41 的翻转点**相同**（网格分辨率下的区间 = (0.9165, 0.95]），
       且与几何平均判据 `GM(w_n) > v` 一致 ⇒ **拓扑那一半不只有闭式，还有一条独立的数值通道；
       两条路在网格分辨率内完全一致；而且这个数值量是尺寸无关的。**
  [T4] ★ **旧接缝口径给出错误的相，且错法是"尺寸依赖的"**（这正是不良约定的特征）：
       N_cell=9 → 错在 λ=0.95/0.97/0.99；17 → 错在 0.95；25 → 错在 0.95/0.97；41 → 恰好全对。
       ⇒ 该 bug 对拓扑通道**也不是无害的**（不只是 P1 周期性），但它的可见程度取决于尺寸
       ⇒ **旧口径下"拓扑标签"不可信**（对错全看尺寸，属偶然）。
  [T5] ✅ quspin 多体扭边界 H 在 U=0 半满的 E_GS(θ) = 2Σ最低 N_cell 个单粒子 ε(θ)（|Δ| ≤ 4e-14，
       L=6/8 × 3 个 θ）⇒ 扭边界键确实取 `t[L-1] = w_{N_cell-1}`。
  ⚠️ λ=0.9165（正好在 λ_topo 上）的 `min|det|` 掉到 0.05/0.02、`min_gap` 掉到 1e-3
     —— 拓扑转变点上 Zak 相位**本身是脆的**（flux loop 上有近简并），
     报"翻转点"时应报**区间**（本审计的网格是 (0.9165, 0.95]）。
  ✅ **`mb_berry` 那条线（`qiskit_simulation/dqap_ssh_hubbard_tbc_berry.py`）不受影响**：
     它走 `dqap_ssh_hubbard.build_ssh_hubbard_hamiltonian(L, v, w, U, ...)` 的**均匀** SSH
     （标量 `v/w`，没有逐键数组、没有准周期序列）⇒ **不存在"序列少一个值"的问题**；
     `mb_berry` 与 `SSHModel.build_tbc_hamiltonian` 是两套独立实现，
     前者的 §8.7 **A1**（`L=2, N=4` 不量子化）与本次 wrap bug **无关**。

用法：
  python aa_ssh_tbc_audit.py                      # T1–T4（约 15 s；但 import ssh_model 需 quspin 环境）
  C:\\...\\quspin_env\\python.exe aa_ssh_tbc_audit.py --quspin   # 追加 T5（多体 ED，约 1 min）
"""

import argparse
import os
import sys
import time

import numpy as np

try:                                    # GBK 控制台安全
    if sys.stdout.encoding and sys.stdout.encoding.lower().replace("-", "") != "utf8":
        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ssh_model as S                    # noqa: E402

V, W = 0.7, 1.0
LAM_TOPO = float(np.sqrt(1.0 - (2.0 * V / W - 1.0) ** 2))     # 0.9165…
GOLDEN = 0.6180339887498949
LAMS = [0.30, 0.60, 0.75, 0.90, 0.9165, 0.95, 0.97, 0.99]
NCELLS = [9, 17, 25, 41]
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "aa_ssh_tbc_audit_log.txt")
_LOGF = open(LOG, "w", encoding="utf-8")


def say(msg=""):
    print(msg)
    _LOGF.write(msg + "\n")
    _LOGF.flush()


def alpha_p(Nc):
    """α 的有理逼近 p/N_cell（与 Tier-2 各脚本同口径）。"""
    from math import gcd
    target = GOLDEN * Nc
    p0 = int(round(target))
    for dd in range(0, Nc):
        cands = {p0} if dd == 0 else {p0 - dd, p0 + dd}
        for c in sorted(cands):
            if 1 <= c < Nc and gcd(c, Nc) == 1:
                return c
    raise RuntimeError


# ── 独立实现的 SP Zak 相位（**不 snap**，也不调上游函数）──────────
def dev_mod2pi(g, expect):
    """相位差（模 2π）：平凡相可能返回 2π 而不是 0 —— 上游 snap 正是为此。"""
    d = (g - expect) % (2.0 * np.pi)
    return float(min(d, 2.0 * np.pi - d))


def raw_zak(tbonds, L, n_theta=61):
    """γ = −angle Π_j det(Ψ_j† Ψ_{j+1})，填最低 L/2 个单粒子态。

    返回 (γ_raw ∈ [0,2π), min_gap, min|det|)。约定与 `compute_sp_zak_phase` 一致
    （`:854-880`：H[i,i+1] = −t_i，边界键 ×e^{iθ}）。
    """
    thetas = 2.0 * np.pi * np.arange(n_theta) / n_theta
    occ, gaps = [], []
    for th in thetas:
        H = np.zeros((L, L), dtype=np.complex128)
        for i in range(L - 1):
            H[i, i + 1] = -tbonds[i]
            H[i + 1, i] = -tbonds[i]
        H[L - 1, 0] = -tbonds[L - 1] * np.exp(1j * th)
        H[0, L - 1] = -tbonds[L - 1] * np.exp(-1j * th)
        ev, evec = np.linalg.eigh(H)
        occ.append(evec[:, : L // 2])
        gaps.append(float(ev[L // 2] - ev[L // 2 - 1]))
    prod, ovmin = 1.0 + 0.0j, 1.0
    for n in range(n_theta):
        det = np.linalg.det(occ[n].T.conj() @ occ[(n + 1) % n_theta])
        prod *= det
        ovmin = min(ovmin, abs(det))
    g = float(-np.angle(prod))
    if g < 0:
        g += 2.0 * np.pi
    return g, min(gaps), ovmin


def seam_bonds(L, lam, phi=0.0):
    """**修正前**的接缝口径：最后一条键取 w(1+λcos(2πα·N_cell+φ))（= w_0）。"""
    Nc = L // 2
    p = alpha_p(Nc)
    alpha = p / Nc
    idx = np.arange(Nc + 1)
    wn = W * (1.0 + lam * np.cos(2.0 * np.pi * alpha * idx + phi))
    hop = np.empty(L, dtype=np.float64)
    for i in range(L - 1):
        hop[i] = V if i % 2 == 0 else wn[(i - 1) // 2]
    hop[L - 1] = float(wn[Nc])                      # ★ 旧口径
    return hop, wn, alpha


# ── T1：实现自检（均匀 SSH）──────────────────────────────────────
def t1():
    say("=" * 78)
    say("[T1] 实现自检：均匀 SSH 的 SP Zak 相位（w>v ⇒ π；w<v ⇒ 0）")
    say("=" * 78)
    ok = True
    for (v, w, expect) in [(0.7, 1.0, np.pi), (1.2, 1.0, 0.0), (1.0, 1.0, None)]:
        L = 8
        m = S.SSHModel(L, v, w, 0.0)
        t = m._tbc_hopping_amplitudes()
        g_raw, gmin, ov = raw_zak(t, L)
        g_up = m.compute_sp_zak_phase(n_theta=61)[0]
        dev = dev_mod2pi(g_raw, expect) if expect is not None else 0.0
        tag = "—" if expect is None else ("✅" if dev < 1e-6 else "❌")
        if expect is not None and dev >= 1e-6:
            ok = False
        say(f"  v={v:.2f} w={w:.2f}  γ_raw/π={g_raw/np.pi:.12f}  γ_upstream/π="
            f"{g_up/np.pi:.12f}  min_gap={gmin:.4f}  min|det|={ov:.6f}  期望 "
            f"{'π' if expect is None else ('π' if expect > 1 else '0')}  {tag}")
    say(f"  ⇒ T1 {'通过' if ok else '**不通过**'}")
    return ok


# ── T2：上游环键表 vs 独立构造 ───────────────────────────────────
def t2():
    say("")
    say("=" * 78)
    say("[T2] `_tbc_hopping_amplitudes()`（上游，修正后）vs 独立构造的完整周期环")
    say("=" * 78)
    ok = True
    for Nc in (3, 17, 41):
        L = 2 * Nc
        for lam in (0.30, 0.90):
            p = alpha_p(Nc)
            alpha = p / Nc
            m = S.SSHModel.from_quasiperiodic(L, V, W, lam, alpha, 0.0)
            t_up = np.asarray(m._tbc_hopping_amplitudes())
            wn = W * (1.0 + lam * np.cos(2.0 * np.pi * alpha * np.arange(Nc) + 0.0))
            t_ref = np.empty(L)
            t_ref[0::2] = V
            t_ref[1::2] = wn[:]                      # 环上胞间键 = 完整一个周期
            dev = float(np.abs(t_up - t_ref).max())
            # 环上胞间键的乘积（= 一个完整周期的乘积）与 OBC 前 Nc-1 条键的对比
            inter = t_up[1::2]
            prod_dev = abs(inter.prod() - wn.prod())
            if dev > 0 or prod_dev > 1e-12:
                ok = False
            say(f"  N_cell={Nc:2d} λ={lam:.2f}  逐键 max|Δ|={dev:.1e}  "
                f"环上胞间键数={inter.size}（应={Nc}）  Π键偏差={prod_dev:.1e}  "
                f"w_boundary={m.qp['w_boundary']:.12f}  wn[N_cell-1]={wn[Nc-1]:.12f}")
    say(f"  ⇒ T2 {'通过（上游环键 = 独立构造，逐位相同）' if ok else '**不通过**'}")
    return ok


# ── T3/T4：准周期环的 SP Zak 相位（修正后 vs 接缝口径）────────────
def t3_t4():
    say("")
    say("=" * 78)
    say(f"[T3/T4] 准周期环的 SP Zak 相位：λ_topo = {LAM_TOPO:.6f}（w>GM(w_n) 的边界）")
    say("  预期：λ < λ_topo ⇒ γ/π = 1（拓扑）；λ > λ_topo ⇒ γ/π = 0（平庸）")
    say("=" * 78)
    rows = []
    for Nc in NCELLS:
        L = 2 * Nc
        p = alpha_p(Nc)
        alpha = p / Nc
        say(f"\n  N_cell={Nc}（L={L}，α={p}/{Nc}={alpha:.10f}）")
        say("    λ      γ_raw/π(修正后)  上游γ/π   min_gap   min|det|  "
            "γ_raw/π(接缝)  Πw_n>v^ncell?")
        for lam in LAMS:
            m = S.SSHModel.from_quasiperiodic(L, V, W, lam, alpha, 0.0)
            t = np.asarray(m._tbc_hopping_amplitudes())
            g_raw, gmin, ov = raw_zak(t, L)
            g_up = m.compute_sp_zak_phase(n_theta=61)[0]
            t_seam, wn, _ = seam_bonds(L, lam)
            g_seam, _, _ = raw_zak(t_seam, L)
            gm = float(np.exp(np.log(wn).mean()))    # 几何平均（= 闭式判据）
            pred = "拓扑" if gm > V else "平庸"
            say(f"    {lam:.4f}  {g_raw/np.pi:+.12f}      {g_up/np.pi:+.6f}   "
                f"{gmin:.5f}   {ov:.6f}   {g_seam/np.pi:+.12f}   {pred}"
                f"（GM={gm:.4f}）")
            rows.append((Nc, lam, g_raw / np.pi, g_seam / np.pi, gm > V))
    say("")
    say("  摘要：γ 是否只在 λ_topo 处翻转（γ/π 按 mod 2 归一，2π≡0）；接缝口径是否给出错的相：")
    for Nc in NCELLS:
        r = [x for x in rows if x[0] == Nc]
        # γ/π 归一到最近的整数倍再 mod 2（避免 1.9999999999996 这种"贴边"被误判）
        norm = [float(int(round(x[2]))) % 2.0 for x in r]
        seam = [float(int(round(x[3]))) % 2.0 for x in r]
        flip = [r[i + 1][1] for i in range(len(r) - 1) if norm[i] != norm[i + 1]]
        wrong = [r[i][1] for i in range(len(r)) if seam[i] != norm[i]]
        say(f"    N_cell={Nc:2d}: γ(修正后) 的翻转点 = {flip if flip else '无'}"
            f"（λ_topo={LAM_TOPO:.4f}；网格分辨率下的区间 = (0.9165, 0.95]）；"
            f"接缝口径给出**错误相**的 λ = {wrong if wrong else '无'}")
    return rows


# ── T5（--quspin）：多体扭边界哈密顿量 ────────────────────────────
def t5():
    say("")
    say("=" * 78)
    say("[T5] 多体扭边界 H（`build_tbc_hamiltonian`，QuSpin）U=0 半满 vs 单粒子 −Σ|ε|")
    say("=" * 78)
    import quspin                                     # noqa: F401  (仅此分支需要)
    ok = True
    for Nc, lam in [(3, 0.60), (3, 0.90), (4, 0.30)]:
        L = 2 * Nc
        p = alpha_p(Nc)
        alpha = p / Nc
        m = S.SSHModel.from_quasiperiodic(L, V, W, lam, alpha, 0.0, U=0.0)
        t = np.asarray(m._tbc_hopping_amplitudes())
        say(f"\n  N_cell={Nc}（L={L}）λ={lam:.2f}  α={p}/{Nc}")
        for th in (0.0, np.pi / 3, 2 * np.pi / 5):
            H = m.build_tbc_hamiltonian(theta=float(th))
            e_mb = float(np.linalg.eigvalsh(H.toarray())[0])
            # 单粒子参考：环谱（同键表、同相位约定）
            Hsp = np.zeros((L, L), dtype=np.complex128)
            for i in range(L - 1):
                Hsp[i, i + 1] = -t[i]
                Hsp[i + 1, i] = -t[i]
            Hsp[L - 1, 0] = -t[L - 1] * np.exp(1j * th)
            Hsp[0, L - 1] = -t[L - 1] * np.exp(-1j * th)
            eps = np.linalg.eigvalsh(Hsp)
            e_sp = float(2.0 * eps[: Nc].sum())
            dev = abs(e_mb - e_sp)
            if dev > 1e-9:
                ok = False
            say(f"    θ={th:.6f}  E_GS(多体)={e_mb:+.12f}  "
                f"2Σ最低N_cell(单粒子)={e_sp:+.12f}  |Δ|={dev:.2e}  "
                f"{'✅' if dev < 1e-9 else '❌'}")
    say(f"  ⇒ T5 {'通过（扭边界键确实取 t[L-1] = w_{N_cell-1}）' if ok else '**不通过**'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quspin", action="store_true",
                    help="追加 T5（需 quspin 环境 py3.9）")
    a = ap.parse_args()
    t0 = time.time()
    say(f"Python: {sys.executable}")
    say(f"numpy:  {np.__version__}   ssh_model: {S.__file__}")
    say(f"λ_topo = {LAM_TOPO:.10f}（v/w={V})  —— A3 审计开始")
    good = [t1(), t2()]
    t3_t4()
    if a.quspin:
        good.append(t5())
    else:
        say("")
        say("[T5] 跳过（未加 --quspin）。用 quspin 环境跑：")
        say("  C:\\Users\\32493\\miniconda3\\envs\\quspin_env\\python.exe "
            "aa_ssh_tbc_audit.py --quspin")
    say("")
    say(f"总耗时 {time.time()-t0:.1f}s；日志: {LOG}")
    say(f"T1/T2 结果: {good}  ⇒ {'全部通过' if all(good) else '**有不过项，见上**'}")
    _LOGF.close()


if __name__ == "__main__":
    main()
