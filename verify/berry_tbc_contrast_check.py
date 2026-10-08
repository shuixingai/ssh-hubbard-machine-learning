#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
berry_tbc_contrast_check.py —— 用**项目原函数**做最小对照（修正版）
================================================================================
## 背景
`floquet/floquet_HFtau_check.py` 的 C 节（我自己搭的通量 Berry 相位）数值与已知相图不符。
当时给的两条理由（"环上 t1<->t2 退化"、"项目用 ±w/2 闭合键"）**已撤回**。
本脚本用项目自己的函数把问题问清：

  A. 项目自己的单粒子参照 `sp_zak_phase`（与我的约定**完全相同**：`H[2L-1,0]=-w e^{iθ}`、
     填最低 L 个态）——它能不能给出 docstring 断言的 π (w>v) / 0 (w<v)？
  B. 项目自己的多体标签 `mb_berry`（**固定粒子数扇区** subsector 基态 + Wilson loop）——
     spin='up' 能否给出 π/0？spin='both' 是否恒为 0？
  C. 我把"全局基态"改成"固定 N 扇区基态"（复刻 sector_gs 的做法）后，能否与 mb_berry 对上？
     （若能对上 => 我 C 节错在"用全局基态"，而不是"这个构造原理上不行"）

## 已确认的事实（上一轮）
用项目 build_ssh_hubbard_hamiltonian，`(v,w)` 与 `(w,v)` 的**多体谱逐位相同**（1e-14，各 θ）。
解析原因：平衡环的单粒子能级是 ±(v+w), ±(v-w) —— **显式对 v<->w 对称**。
所以"整环 + 单个通量"**在谱层面**分不出两相；能否在**态/相位层面**分出，正是本脚本要问的。

用法
--------------------------------------------------------------------------------
    python berry_tbc_contrast_check.py
"""
import os
import sys

import numpy as np
from scipy.sparse.linalg import eigsh

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE),
                                "qiskit_simulation"))
from dqap_ssh_hubbard import build_tbc_hamiltonian                 # noqa: E402
from dqap_ssh_hubbard_tbc_berry import (sp_zak_phase, snap_pi,     # noqa: E402
                                        DEGEN_TOL)

LOG = []


def say(s=""):
    print(s)
    LOG.append(s)


# ---------- 复刻 sector_gs 的"固定扇区基态"，用于 C 的对照 ----------
def sector_gs_vec(M, N, k=2):
    n_qubits = int(round(np.log2(M.shape[0])))
    POP = np.array([bin(i).count('1') for i in range(M.shape[0])])
    mask = POP == N
    idx = np.where(mask)[0]
    sub = M[mask][:, mask]
    evals, evecs = eigsh(sub, k=min(k, len(idx) - 1), which='SA')
    order = np.argsort(evals.real)
    evals = evals.real[order]
    vec = np.zeros(M.shape[0], dtype=complex)
    vec[idx] = evecs[:, order[0]]
    return vec, evals


def gamma_fixed_sector(L, v, w, U, spin, n_theta, N):
    """复刻 mb_berry，但返回 (gamma, min_ov, min_gap)。"""
    prod = 1.0 + 0.0j
    prev = None
    ovs, gaps = [], []
    for j in range(n_theta + 1):
        th = 2.0 * np.pi * (j % n_theta) / n_theta
        M = build_tbc_hamiltonian(L, v, w, U, float(th), spin=spin)\
            .to_matrix(sparse=True).tocsr()
        vec, ev = sector_gs_vec(M, N, k=2)
        if prev is not None:
            z = np.vdot(prev, vec)
            prod *= z
            ovs.append(abs(z))
            gaps.append(ev[1] - ev[0] if len(ev) > 1 else np.nan)
        prev = vec
    return -np.angle(prod), min(ovs), min(gaps)


def main():
    say("=" * 94)
    say("用项目原函数做最小对照：通量环到底能不能分出 v<w 与 v>w？")
    say("=" * 94)

    pairs = [(0.5, 1.0), (1.0, 0.5), (0.7, 1.0), (1.0, 0.7), (0.5, 0.5)]

    # -----------------------------------------------------------------
    say("\n" + "=" * 94)
    say("A  项目自己的单粒子参照 sp_zak_phase（约定与我完全相同，填最低 L 个态）")
    say("   docstring 断言：w > v → pi；w < v → 0")
    say("=" * 94)
    say(f"  {'L':>3s} {'(v, w)':>14s} {'gamma':>10s} {'gamma/pi':>10s} {'snap':>8s}  判定")
    a_ok = {}
    for L in (2, 3, 4):
        for (v, w) in pairs:
            g = sp_zak_phase(L, v, w, n_theta=61)
            s, ok = snap_pi(g)
            gp = g / np.pi
            exp = "pi" if w > v else ("0" if w < v else "pi/0 简并")
            good = (ok and ((abs(abs(gp) - 1) < 1e-6 and exp == "pi")
                            or (abs(gp) < 1e-6 and exp == "0")))
            if w != v:
                a_ok[(L, v, w)] = good
            say(f"  {L:3d} {f'({v},{w})':>14s} {g:10.5f} {gp:10.4f} "
                f"{'pi' if s else '?':>8s}   期望 {exp}  "
                f"{'✓' if good else ('✗' if w != v else '')}")
    say(f"  => A 汇总：{sum(a_ok.values())}/{len(a_ok)} 个非简并情形符合断言")

    # -----------------------------------------------------------------
    say("\n" + "=" * 94)
    say("B  项目的多体标签 mb_berry（固定粒子数扇区 + Wilson loop）")
    say("   spin='up'   → docstring 断言 U=0 时 pi (w>v) / 0 (w<v)（Z2 电荷 Berry phase）")
    say("   spin='both' → docstring 断言自旋半满时恒为 0")
    say("=" * 94)
    Lb = 2
    Nb = 2 * Lb          # 半满：4L 个自旋轨道的一半
    say(f"  L = {Lb}，半满扇区 N = {Nb}（N_TARGET=8 是 L=4 的，此处显式传）")
    say("")
    say(f"  {'spin':>6s} {'(v, w)':>14s} {'U':>5s} {'gamma':>9s} {'gamma/pi':>10s} "
        f"{'snap':>7s} {'min_ov':>9s} {'min_gap':>9s}  判定")
    for spin in ('up', 'both'):
        for (v, w) in pairs:
            for U in (0.0, 0.5):
                g, ov, gap = gamma_fixed_sector(Lb, v, w, U, spin, 24, Nb)
                s, ok = snap_pi(g)
                gp = g / np.pi
                tag = ""
                if U == 0.0:
                    if spin == 'up':
                        tag = "期望 " + ("pi" if w > v else "0")
                    else:
                        tag = "期望 0"
                say(f"  {spin:>6s} {f'({v},{w})':>14s} {U:5.1f} {g:9.5f} {gp:10.4f} "
                    f"{'pi' if s else '?':>7s} {ov:9.2e} {gap:9.2e}  {tag}")

    say("\n" + "=" * 94)
    say("读法")
    say("=" * 94)
    say("  * A 若全 ✓ => \"整环 + 完整 w 闭合键 + 填下带\"这个单粒子构造**是有效的**")
    say("    => 我的 C 节错在自己的实现细节（最可能是用了**全局基态**而非固定扇区），")
    say("       而**不是**\"这个构造原理上分不出两相\"（那条理由已撤回）。")
    say("  * A 若有 ✗ => 项目自己的单粒子参照也复现不了断言，需要进一步查。")
    say("  * B 的 min_ov 若 ≪1 或 min_gap < 1e-3 => 该行 γ 不可靠（简并/近简并），")
    say("    此时**不能**据该行下结论。")
    say("=" * 94)
    return 0


if __name__ == "__main__":
    code = main()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "berry_tbc_contrast_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    sys.exit(code)
