#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tier2_step0_d2_c2_irrational.py —— D2：用**无理 α** 重测 C2 的 `δE_κφ` 判据
================================================================================
动机（主文档 §3.3.12 B：「C2 双精度不可分辨」）：
  Step 0 的 C2 用的是**有理逼近** `α = p/N_cell`，环上恰好承载一个完整周期 ⇒
  **Weyl 等分布**使低阶迹严格 φ 无关 ⇒ `E_GS(φ)` 的依赖只剩 winding 贡献 ⇒ 指数小
  ⇒ 分母落到 `E₀` 的 ulp 上 ⇒ 比值无意义。

  D1-a 的诊断（`tier2_step0_d1_phi_kappa_sensitivity.py`）**推翻了这条的普适性**：
  换成**无理** α（golden = 0.6180339887…）后 `ptp_φ(E_GS)` 变成 **O(1)**（0.19–3.2），
  比有理口径大 **10–14 个数量级**，且尺寸无关（N_cell=17 → 41：2.80 → 2.68 @ λ=0.90）。

  ⇒ 本脚本回答：**放弃 P1、用无理 α + 全程 φ 扫描，`δE_κφ` 能不能算？**（这正是文献的做法：
     它们用固定的无理 τ=1/√2 在 N=17/41/99 的环上，**不要求** φ-周期性。）

方法（判据定义照抄，不"改进"）：
  `δE_κφ = [E_GS(φ₀,κ₀+δs) − E_GS(φ₀,κ₀)] / [E_GS(φ₀+δs,κ₀) − E_GS(φ₀,κ₀)]`
  `(φ₀,κ₀) = argmin E_GS(φ,κ)`，δs ∈ {π/20, π/40, π/80}（与 Step 0 同）。
  ⚠️ 与 Step 0 的唯一差别：φ 的**粗网格扫 [0,2π)**（不利用 P1，因为无理 α 下 P1 不成立），
     并且**同时报告分子/分母的 ulp 分辨性**（Step 0 的教训：两量之比必须先报噪声底）。

输出：`tier2_step0_d2_c2_irrational.npz` + 同名 log。
用法：python tier2_step0_d2_c2_irrational.py
"""

import os
import sys
import time

import numpy as np

try:
    if sys.stdout.encoding and sys.stdout.encoding.lower().replace("-", "") != "utf8":
        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tier2_step0_c1c2_kappa_phi as base        # noqa: E402  ★ 零口径漂移（只借 eps_sorted/E_gs_of）

GOLDEN = base.GOLDEN
DS = [np.pi / 20, np.pi / 40, np.pi / 80]
NPZ_OUT = os.path.join(HERE, "tier2_step0_d2_c2_irrational.npz")
LOG = os.path.join(HERE, "tier2_step0_d2_c2_irrational_log.txt")
_LOGF = open(LOG, "w", encoding="utf-8")


def say(msg=""):
    print(msg)
    _LOGF.write(msg + "\n")
    _LOGF.flush()


def find_gs_min_full(L, lam, alpha, n_phi=33, n_kap=33, n_ref=2):
    """粗网格（φ 全程 [0,2π)）+ 两轮局部细化，找 E_GS(φ,κ) 最小点。

    κ 方向周期 2π（穿环通量，规范等价）；φ 方向对无理 α **没有** 2π/N_cell 周期性
    ⇒ 必须全程扫（这是与 base.find_gs_min 的唯一区别）。
    """
    phis = np.linspace(0.0, 2 * np.pi, n_phi, endpoint=False)
    kaps = np.linspace(0.0, 2 * np.pi, n_kap, endpoint=False)
    best = (np.inf, 0.0, 0.0)
    for ka in kaps:
        for ph in phis:
            e = base.E_gs_of(base.eps_sorted(L, lam, alpha, ph, ka))
            if e < best[0]:
                best = (e, ph, ka)
    e0, ph0, ka0 = best
    hph = (2 * np.pi) / n_phi
    hka = (2 * np.pi) / n_kap
    for _ in range(n_ref):
        cand = (np.inf, ph0, ka0)
        for dp in np.linspace(-hph, hph, 5):
            for dk in np.linspace(-hka, hka, 5):
                e = base.E_gs_of(base.eps_sorted(L, lam, alpha, ph0 + dp, ka0 + dk))
                if e < cand[0]:
                    cand = (e, ph0 + dp, ka0 + dk)
        e0, ph0, ka0 = cand
        hph /= 4.0
        hka /= 4.0
    return ph0, ka0, e0


def run_point(L, lam, alpha):
    ph0, ka0, e0 = find_gs_min_full(L, lam, alpha)
    ulp = float(np.spacing(abs(e0)))
    num = np.zeros(len(DS))
    den = np.zeros(len(DS))
    for i, d in enumerate(DS):
        num[i] = base.E_gs_of(base.eps_sorted(L, lam, alpha, ph0, ka0 + d)) - e0
        den[i] = base.E_gs_of(base.eps_sorted(L, lam, alpha, ph0 + d, ka0)) - e0
    ratio = np.full(len(DS), np.nan)
    nz = 0
    for i in range(len(DS)):
        if den[i] == 0.0:
            nz += 1
        else:
            ratio[i] = num[i] / den[i]
    return ph0, ka0, e0, ulp, num, den, ratio, nz


def main():
    t0 = time.time()
    say(f"Python: {sys.executable}")
    say(f"numpy:  {np.__version__}")
    say(f"环/谱口径来自: {base.__file__}（2026-10-12 wrap 修正后）")
    say(f"α = golden = {GOLDEN}（**无理**；P1 不成立 ⇒ φ 全程扫）")
    say("=" * 88)
    say("D2：无理 α 下的 δE_κφ（(φ₀,κ₀) = E_GS 全程最小点；粗网格 33×33 + 两轮细化）")
    say("=" * 88)
    plan = [(17, [0.30, 0.60, 0.85, 0.90, 0.9165, 0.95, 0.99]),
            (41, [0.30, 0.60, 0.85, 0.90, 0.9165, 0.95, 0.99]),
            (99, [0.85, 0.9165, 0.95])]
    rows = []
    say("")
    say("  N_cell   λ       φ₀       κ₀        E₀            ulp       "
        "δE(d=π/20)        δE(π/40)        δE(π/80)      |num|/ulp  |den|/ulp  判")
    for Nc, lams in plan:
        L = 2 * Nc
        for lam in lams:
            ph0, ka0, e0, ulp, num, den, ratio, nz = run_point(L, lam, GOLDEN)
            rn = float(np.nanmax(np.abs(num)) / ulp)
            rd = float(np.nanmax(np.abs(den)) / ulp)
            verdict = "可分辨" if (rd >= 100 and rn >= 100) else (
                "**分母不可分辨**" if rd < 10 else "边缘")
            say(f"  {Nc:4d}   {lam:.4f}  {ph0:8.4f} {ka0:8.4f}  {e0:+.10f}  "
                f"{ulp:.2e}  {ratio[0]:+12.5f}  {ratio[1]:+12.5f}  {ratio[2]:+12.5f}  "
                f"{rn:9.1f} {rd:9.1f}  {verdict}")
            rows.append((Nc, lam, ph0, ka0, e0, ulp, num, den, ratio, rn, rd, nz))
    say("")
    say("  分析：δE_κφ 随 λ 的走向（判据语义：→∞ 离域/对 φ 不敏感；→0 局域/对通量不敏感；=1 自对偶）")
    say("    N_cell   λ        δE(π/20)   δE(π/40)   δE(π/80)   三个 d 是否一致(±0.15)?")
    for (Nc, lam, _p, _k, _e, _u, _n, _d, r, _rn, _rd, _nz) in rows:
        spread = np.nanmax(r[:2]) - np.nanmin(r[:2]) if not np.all(np.isnan(r)) else np.nan
        ok = "是" if np.isfinite(spread) and spread < 0.15 else "否"
        say(f"    {Nc:5d}   {lam:.4f}   {r[0]:+10.5f}  {r[1]:+10.5f}  {r[2]:+10.5f}   {ok}")
    say("")
    say("  与 **有理逼近口径**（Step 0 的 C2）对照：那批比值是 0.5/2.0/1.1e9 型有理噪声、")
    say("  13/21 格点分母 ≤10 ulp、3 格点分母恰为 0；本表请直接看 |den|/ulp 列。")
    np.savez_compressed(
        NPZ_OUT,
        D2_Ncell=np.array([r[0] for r in rows]),
        D2_lam=np.array([r[1] for r in rows]),
        D2_phi0=np.array([r[2] for r in rows]),
        D2_kappa0=np.array([r[3] for r in rows]),
        D2_E0=np.array([r[4] for r in rows]),
        D2_ulp=np.array([r[5] for r in rows]),
        D2_num=np.array([r[6] for r in rows]),
        D2_den=np.array([r[7] for r in rows]),
        D2_ratio=np.array([r[8] for r in rows]),
        D2_num_over_ulp=np.array([r[9] for r in rows]),
        D2_den_over_ulp=np.array([r[10] for r in rows]),
        D2_n_zero_den=np.array([r[11] for r in rows]),
        meta_alpha=np.array(GOLDEN),
        meta_note=np.array("D2 只读诊断：无理 α（golden），φ 全程扫，不用 P1"))
    say("")
    say(f"已保存: {NPZ_OUT}")
    say(f"总耗时 {time.time()-t0:.1f}s；日志: {LOG}")
    _LOGF.close()


if __name__ == "__main__":
    main()
