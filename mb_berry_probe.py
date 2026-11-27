"""mb_berry_probe.py -- per-spin (只拧 ↑) 多体 Berry 相 / 准周期环上的 Z2 候选尺子

背景（2026-11-03）
-----------------
问题 A = 「U 把 lambda_topo 推多少」需要一把**同一把尺子的 U!=0 版本**。
体隙脊线试过：L=32 没有内部极小、L=50 的极小只有 0.3% 深且随 L 漂（0.99/0.945/0.92/0.91）
=> 和 lambda_c 同类的平滑漂移量，不能当尺子。

本脚本换的是我们自己在 v29 审计里验过的那个量：
  **准周期环上的 Berry 相在 lambda_topo = 0.916515 处精确翻转，四个尺寸翻转点相同。**
离散、不漂、不浅 —— 这才是尺子该有的性质。

不能用 compute_mb_zak_phase()：它两个自旋一起拧，半满 SU(2) 下总 Berry 相恒为 0（mod 2pi），
与拓扑无关。本脚本走 `build_tbc_hamiltonian(theta, spin="up")`：
只给 ↑ 加扭相、↓ 照常闭合 ⇒ gamma_up = 2*pi*P_up，P_up in {0, 1/2} ⇒ gamma in {0, pi}。

验证闸门（先只跑 U=0）
-----------------------
U=0 时 ↑ 与 ↓ 解耦，gamma_up 必须精确退回单粒子 Zak 相：
应当看到 gamma/pi 在 lambda = 0.9165 附近从 0 跳到 1（或反向），且**翻转点不随 L 动**。
  * 复现  => 这是 U!=0 可用的尺子，问题 A 可以开始
  * 不复现 => 它不是尺子，问题 A 用现有工具答不了，收尾写负结果

用法
----
  # 闸门（U=0，L=8/10）
  python mb_berry_probe.py --Ls 8,10 --lams 0.85,0.88,0.90,0.92,0.95 --Us 0 --n-theta 21
  # 通过后再上相互作用
  python mb_berry_probe.py --Ls 8,10 --lams 0.85,0.88,0.90,0.92,0.95 --Us 0,0.5,1.0 --n-theta 21

输出列：gamma/pi、最小重叠 |<gs(th)|gs(th+dth)>| 的跌幅、θ 扫中最小 GS gap、量子化判决。
"""

import argparse
import numpy as np

from ssh_model import SSHModel

ALPHA = {
    "golden": (np.sqrt(5.0) - 1.0) / 2.0,
    "sqrt2": np.sqrt(2.0) - 1.0,
    "1pi": 1.0 / np.pi,
}

DENSE_MAX = 1200          # 状态数 <= 这个值走稠密 eigh，否则 eigsh(k=2)
# 2026-11-03 更正：原来是 8000，导致 L=8（Ns=4900）走稠密 eigh，(4900,4900) complex128
# = 366 MiB；θ 扫 21 次反复分配，第二个 λ 就 OOM（numpy _ArrayMemoryError）。
# L=10（Ns=63504）反而因为超过阈值走 eigsh 所以没事。阈值降到 1200 后两个尺寸都走稀疏。


def parse_list(s, cast):
    return [cast(x) for x in str(s).split(",") if x.strip() != ""]


def gs_and_gap(model, theta, spin):
    """返回 (基态向量, E0, E1-E0)。同时要 E1 是为了诊断简并——简并时 Berry 相无定义。"""
    H = model.build_tbc_hamiltonian(theta, spin=spin)
    Ns = model._basis.Ns
    if Ns <= DENSE_MAX:
        mat = H.tocsr().toarray()
        w, v = np.linalg.eigh(mat)
        del mat
        return v[:, 0], float(w[0]), float(w[1] - w[0])
    from scipy.sparse.linalg import eigsh
    try:
        w, v = eigsh(H.tocsr(), k=2, which="SA")
    except Exception:                                   # 简并谱上 ARPACK 可能不收敛
        mat = H.tocsr().toarray()
        w, v = np.linalg.eigh(mat)
        del mat
    idx = np.argsort(w)
    w = w[idx]
    v = v[:, idx]
    return v[:, 0], float(w[0]), float(w[1] - w[0])


def berry_up(model, spin, n_theta):
    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    gs_list, gaps = [], []
    for th in thetas:
        g, _, gap = gs_and_gap(model, th, spin)
        gs_list.append(g)
        gaps.append(gap)

    prod = 1.0 + 0.0j
    min_ov = 1.0
    for n in range(n_theta):
        ov = np.vdot(gs_list[n], gs_list[(n + 1) % n_theta])
        prod *= ov
        min_ov = min(min_ov, abs(ov))

    gamma = -np.angle(prod)
    if gamma < 0:
        gamma += 2.0 * np.pi
    return gamma, 1.0 - min_ov, float(min(gaps))


def quantised(gamma):
    """最近的是 0 还是 pi，偏差多大。"""
    x = gamma / np.pi
    for target in (0.0, 1.0, 2.0):
        if abs(x - target) <= 0.5:
            return target, abs(x - target), x
    return np.nan, np.nan, x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ls", type=str, default="8,10")
    ap.add_argument("--lams", type=str, default="0.85,0.88,0.90,0.92,0.95")
    ap.add_argument("--Us", type=str, default="0")
    ap.add_argument("--alpha", type=str, default="golden")
    ap.add_argument("--spin", type=str, default="up", choices=["up", "down"])
    ap.add_argument("--n-theta", dest="n_theta", type=int, default=21)
    ap.add_argument("--v", type=float, default=0.7)
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--phi", type=float, default=0.0)
    a = ap.parse_args()

    Ls = parse_list(a.Ls, int)
    lams = parse_list(a.lams, float)
    Us = parse_list(a.Us, float)
    if a.alpha in ALPHA:
        alpha = ALPHA[a.alpha]
    else:
        alpha = float(a.alpha)

    print(f"mb_berry_probe: spin={a.spin}  alpha={a.alpha}({alpha:.10f})  "
          f"n_theta={a.n_theta}  lambda_topo(closes form)=0.916515139")
    print(f"{'L':>3} {'U':>4} {'lam':>5} {'gam/pi':>7} {'near':>5} {'dev':>6} "
          f"{'ovdrop':>9} {'minGap':>9}  verdict")
    for L in Ls:
        for U in Us:
            for lam in lams:
                model = SSHModel.from_quasiperiodic(
                    L, a.v, a.w, lam, alpha, phi=a.phi, U=U)
                gamma, ovdrop, min_gap = berry_up(model, a.spin, a.n_theta)
                target, dev, x = quantised(gamma)
                if dev > 0.10:
                    verdict = "NOT-QUANTISED"
                elif target == 0.0:
                    verdict = "TRIV (gamma=0)"
                elif target == 1.0:
                    verdict = "TOPO (gamma=pi)"
                else:
                    verdict = "g=2pi (equivalent to 0)"
                print(f"{L:>3} {U:>4g} {lam:>5.2f} {x:>7.3f} {target:>5.0f} "
                      f"{dev:>6.3f} {ovdrop:>9.2e} {min_gap:>9.2e}  {verdict}")
    print()
    print("GATE: in the U=0 rows, gam/pi must FLIP between 0 and 1 near lambda=0.9165,")
    print("      and the flip point must NOT drift with L. dev < 0.05; ovdrop << 1;")
    print("      minGap > 1e-6 (a degenerate GS makes the Berry phase meaningless).")
    print("      L=8 is known to be too small (stays TOPO at lam=0.92) -> always check L>=10.")


if __name__ == "__main__":
    main()
