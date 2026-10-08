#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
t2p_structure_check.py —— 次近邻跃迁 t2' 到底该写成什么？

动机：主文档 `主线修正备忘_..._20260928.md` 里 t2' 有两处说法不一致：
  第 250 行（§3.2 目标 2 表）：`t2' sum_i (c†_{i+2} c_i + h.c.)`   <- 单个均匀求和
  第 240 行（§3.2 目标 1b）  ：「加次近邻 t2' 破坏手征对称（d_z != 0）」

二者不可能同时成立。本脚本用两带布洛赫哈密顿量判定。

模型（2 格点原胞，A_n / B_n，NN 跳跃 t1 胞内、t2 胞间）：
  次近邻只连**同子格**：A_n <-> A_{n+1} 振幅 tA，B_n <-> B_{n+1} 振幅 tB。
  布洛赫：
      H(k) = [[ 2 tA cos k ,  t1 + t2 e^{-ik} ],
              [ t1 + t2 e^{ik},   2 tB cos k   ]]
  即  d_0 = (tA + tB) cos k ,  d_z = (tA - tB) cos k
      d_x + i d_y 由 NN 部分给出（与 t2' 无关）

关键判据：
  * 手征对称 Gamma H Gamma = -H （Gamma = sigma_z）要求 d_0 = 0 **且** d_z = 0
  * 均匀求和 <=> tA = tB <=> d_z = 0 但 d_0 != 0
  * 观测量：直接隙 2*min_k|d|、间接隙 min E_+ - max E_-、Zak 相位（Wilson loop）
"""
import sys
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

T1, T2 = 0.8, 1.0          # t1 < t2 : 拓扑相
NK = 600


def bloch(k, t1, t2, tA, tB):
    h = t1 + t2 * np.exp(-1j * k)
    return np.array([[2.0 * tA * np.cos(k), h],
                     [np.conj(h), 2.0 * tB * np.cos(k)]], dtype=complex)


def bands(t1, t2, tA, tB, nk=NK):
    ks = np.linspace(-np.pi, np.pi, nk, endpoint=False)
    E = np.empty((nk, 2), dtype=float)
    V = np.empty((nk, 2, 2), dtype=complex)
    for i, k in enumerate(ks):
        w, v = np.linalg.eigh(bloch(k, t1, t2, tA, tB))
        E[i] = w
        V[i] = v
    return ks, E, V


def zak_phase(V):
    """占据下带的 Wilson loop；返回 (gamma, min_overlap)。用固定规范(列相位)。"""
    nk = V.shape[0]
    u = V[:, :, 0].copy()
    # 去掉每点的整体相位以避免数值噪声（Wilson loop 本身规范不变，但这样做更稳）
    u = u / np.abs(u)
    prod = 1.0 + 0j
    mo = 1.0
    for j in range(nk):
        ov = np.vdot(u[j], u[(j + 1) % nk])
        mo = min(mo, abs(ov))
        prod *= ov
    return float(-np.angle(prod)), float(mo)


def report(tag, t1, t2, tA, tB):
    ks, E, V = bands(t1, t2, tA, tB)
    d0 = (tA + tB) * np.cos(ks)
    dz = (tA - tB) * np.cos(ks)
    Emax_lo = E[:, 0].max()
    Emin_up = E[:, 1].min()
    indirect = float(Emin_up - Emax_lo)
    direct = float((E[:, 1] - E[:, 0]).min())
    gam, mo = zak_phase(V)
    chir = float(np.max(np.abs(np.array([d0, np.zeros_like(d0), np.zeros_like(d0), dz]))))
    print(f"  {tag:26s} tA={tA:+.2f} tB={tB:+.2f} | "
          f"d0max={np.max(np.abs(d0)):.3f} dzmax={np.max(np.abs(dz)):.3f} | "
          f"直接隙={direct:.4f} 间接隙={indirect:+.4f} | "
          f"Zak={gam:+.6f} min_ov={mo:.4f} | 破手征={chir > 1e-12}")


def eigenvec_distance(tA, tB):
    """与 t2'=0 时本征矢的最大偏差（1 - |<u|u0>|）。"""
    _, _, V0 = bands(T1, T2, 0.0, 0.0)
    _, _, V = bands(T1, T2, tA, tB)
    worst = 0.0
    for i in range(V.shape[0]):
        ov = abs(np.vdot(V0[i, :, 0], V[i, :, 0]))
        worst = max(worst, 1.0 - ov)
    return worst


def main():
    print("=" * 96)
    print("t2' 结构检查：次近邻跃迁必须是**子格相关**的，均匀求和会退化")
    print("=" * 96)
    print(f"  基准：t1 = {T1}, t2 = {T2}  (|t1-t2| = {abs(T1-T2):.2f}, 直接隙 = {2*abs(T1-T2):.2f})")
    print(f"  手征对称要求 d_0 = 0 且 d_z = 0；均匀次近邻给出 d_0 != 0, d_z = 0")
    print()

    print("  --- (1) 无次近邻 ---")
    report("baseline", T1, T2, 0.0, 0.0)

    print("\n  --- (2) 均匀次近邻  tA = tB  <=> 第250行的 `t2' sum_i (c†_{i+2} c_i + h.c.)` ---")
    for x in (0.05, 0.10, 0.20, 0.40):
        report("uniform", T1, T2, x, x)

    print("\n  --- (3) 子格反对称次近邻  tB = -tA  =>  d_z != 0 ---")
    for x in (0.05, 0.10, 0.20, 0.40):
        report("antisym", T1, T2, x, -x)

    print("\n  --- (4) 子格不等次近邻  tA != tB (都非零)  =>  d_0, d_z 都非零 ---")
    for (a, b) in ((0.30, 0.10), (0.40, 0.20), (0.20, 0.40), (0.30, -0.10)):
        report("inequivalent", T1, T2, a, b)

    print("\n  --- (5) 本征矢相对 t2'=0 的变化（1-|<u|u0>| 的最大值）---")
    for (a, b, tag) in ((0.20, 0.20, "uniform tA=tB"),
                        (0.20, -0.20, "antisym tB=-tA"),
                        (0.30, 0.10, "inequivalent")):
        print(f"      {tag:18s} 最大偏差 = {eigenvec_distance(a, b):.3e}")

    print("\n  --- (6) 均匀次近邻把绝缘体杀掉的临界值：间接隙 = 2|t1-t2| - 4|tA| ---")
    tc = abs(T1 - T2) / 2.0
    print(f"      预言：|tA| = |t1-t2|/2 = {tc:.4f} 时间接隙闭合（远早于直接隙在 t1=t2 才闭）")
    for x in (0.5 * tc, 0.9 * tc, tc, 1.1 * tc):
        report(f"uniform x={x:.4f}", T1, T2, x, x)

    print("\n" + "=" * 96)
    print("结论")
    print("=" * 96)
    print("  * 均匀次近邻 (tA=tB)：d_0 != 0, d_z = 0  =>  本征矢**完全不变**，Zak 相位**完全不变**")
    print("    => 对 Z2 标签是**纯冗余**（和 Floquet 交错在位驱动同类）")
    print("    而且它还会先让**间接隙**闭合 => 把绝缘体变成金属（半满时 Zak 相位无意义）")
    print("  * 必须写成**子格相关**的次近邻（tA != tB，含反对称 tB=-tA）才真正破手征对称")


if __name__ == "__main__":
    main()
