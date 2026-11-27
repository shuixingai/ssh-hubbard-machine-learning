# -*- coding: utf-8 -*-
r"""B 基准校准：U=0 单粒子两条独立标尺

(1) 谱局域化算符 (spectral localizer, Loring-Hastings 型)
    L_lam(x) = (H - lam) (x) sigma_z + kappa (X - x) (x) sigma_x
    一维手征体系在体隙内应当指数量子化。它自带"局域化算符间隙"
    min|spec(L)| 作为**自证信号**：间隙大 -> 读数可信；间隙塌 -> 读数不可信。
    这正是 gamma_up 缺的东西（gamma_up 只报一个 mod pi 的数，没有误差棒）。

(2) 自由费米子 Resta 极化（Slater 行列式版，可到 N=640 格点）
    与 DMRG 的 gamma_up 完全同一个量，只是用自由费米子算到远大于 L=120。
    产出 lambda_flip(L) 的**有限尺寸偏置律**，并检验假设：
        H1: flip 点是否恰好落在"有限链精确零模判据" GM(w_n) > v 的穿越点上。
    若成立，则 gamma_up 在有限 L 的偏差完全由 GM(w_n) 决定，是可预测的。

约定：与 ssh_model.SSHModel 完全一致（偶数位 = A_n，奇数位 = B_n；
       bond i 连接格点 i,i+1，幅度 -hop[i]）。
      U=0 时上下自旋退化，所以"spin-up"单粒子链 = 自旋无关单粒子链。

用法
----
python B_benchmark_probe.py                 # 两段都做
python B_benchmark_probe.py --part 1        # 只做 localizer
python B_benchmark_probe.py --part 2        # 只做 Resta
python B_benchmark_probe.py --part 2 --nmax 320
"""

import argparse
import numpy as np

from ssh_model import SSHModel

SX = np.array([[0.0, 1.0], [1.0, 0.0]])
SZ = np.array([[1.0, 0.0], [0.0, -1.0]])
SY = np.array([[0.0, -1.0j], [1.0j, 0.0]])

ALPHA_GOLD = 0.6180339887498949
LAM_TOPO = 0.916515139  # 精确解析值 sqrt(1-(2v/w-1)^2), v=0.7,w=1


# ──────────────────────────────────────────────────────────────────────
#  单粒子哈密顿量
# ──────────────────────────────────────────────────────────────────────

def chain_hops(ncell, v, w, lam, alpha, phi=0.0):
    """返回 (开链 bond 幅度长度 2*ncell-1, 回绕 bond 幅度)。"""
    m = SSHModel.from_quasiperiodic(2 * ncell, v, w, lam, alpha, phi=phi)
    return m._hopping_amplitudes(), m.qp["w_boundary"], m


def build_sp(nsite, hops, wrap=None, theta=0.0):
    """H[i,i+1] = -hops[i]; 若给 wrap 则加回绕 bond, 相位 theta。"""
    cplx = wrap is not None and abs(theta) > 1e-14
    H = np.zeros((nsite, nsite), dtype=complex if cplx else float)
    for i, h in enumerate(hops):
        H[i, i + 1] = -h
        H[i + 1, i] = -h
    if wrap is not None:
        ph = np.exp(1j * theta) if cplx else 1.0
        H[nsite - 1, 0] = -wrap * ph
        H[0, nsite - 1] = -wrap * np.conj(ph)
    return H


# ──────────────────────────────────────────────────────────────────────
#  Part 1 : spectral localizer
# ──────────────────────────────────────────────────────────────────────

def localizer_readings(H, lam, x0, kappa):
    """返回 (nu1, nu2_re, nu2_im, locgap, n_neg)。"""
    n = H.shape[0]
    X = np.arange(n, dtype=float)
    dx = X - x0
    Lc = (np.kron(H - lam * np.eye(n), SZ)
          + kappa * np.kron(np.diag(dx), SX))
    ev, U = np.linalg.eigh(Lc)
    sgn = U @ np.diag(np.sign(ev)) @ U.conj().T
    M_sy = np.kron(np.eye(n), SY)
    M_sxz = np.kron(np.eye(n), SX @ SZ)
    nu1 = 0.5 * float(np.trace(sgn @ M_sy).real)
    t2 = 0.5 * np.trace(sgn @ M_sxz)
    return nu1, float(t2.real), float(t2.imag), float(np.min(np.abs(ev))), \
        int(np.sum(ev < 0))


def part1(v, w, alpha, ncell, kappas, nlam, lam_lo, lam_hi):
    hops, _, m = chain_hops(ncell, v, w, 0.0, alpha)
    n = 2 * ncell
    print("\n" + "=" * 78)
    print("[Part 1] spectral localizer (U=0, OBC)")
    print(f"  N = {n} 格点 ({ncell} 个胞), v={v}, w={w}, alpha={alpha:.15f}")
    print(f"  解析拓扑边界 lambda_topo = sqrt(1-(2v/w-1)^2) = {LAM_TOPO:.6f}")
    print("=" * 78)
    lams = np.linspace(lam_lo, lam_hi, nlam)

    for kappa in kappas:
        for frac in (0.5, 0.25):
            x0 = frac * (n - 1)
            print(f"\n  kappa={kappa:g}  x0={x0:.2f} (N-1 的 {frac:g})")
            hdr = (f"  {'lam':>6} {'GM/v':>8} {'nu1':>9} {'nu2.re':>9} "
                   f"{'nu2.im':>9} {'locgap':>9}")
            print(hdr)
            print("  " + "-" * (len(hdr) - 2))
            for lam in lams:
                hops, _, mm = chain_hops(ncell, v, w, lam, alpha)
                H = build_sp(n, hops)
                nu1, nu2r, nu2i, gap, nneg = localizer_readings(
                    H, 0.0, x0, kappa)
                gmv = mm.geometric_mean_w() / v
                print(f"  {lam:6.3f} {gmv:8.4f} {nu1:9.4f} {nu2r:9.4f} "
                      f"{nu2i:9.4f} {gap:9.4f}")


# ──────────────────────────────────────────────────────────────────────
#  Part 2 : 自由费米子 Resta 极化
# ──────────────────────────────────────────────────────────────────────

def resta_free(nsite, hops, wrap, ntheta):
    """返回 (gamma/pi, min_gap)。半满: nsite/2 个占据轨道。"""
    nocc = nsite // 2
    occs = []
    gaps = []
    for k in range(ntheta):
        th = 2.0 * np.pi * k / ntheta
        H = build_sp(nsite, hops, wrap=wrap, theta=th)
        ev, V = np.linalg.eigh(H)
        occs.append(V[:, :nocc])
        gaps.append(float(ev[nocc] - ev[nocc - 1]))
    ang = 0.0
    prod_mag = 1.0
    for k in range(ntheta):
        k2 = (k + 1) % ntheta
        O = occs[k].conj().T @ occs[k2]
        d = np.linalg.det(O)
        ang += float(np.angle(d))
        prod_mag *= abs(d)
    gamma = -ang
    gamma = float(np.mod(gamma, 2.0 * np.pi))
    # prod_mag = |prod det O|: 对真正有隙的绝热回路应 ≈ 1.
    # <<1 说明 theta 网格跨过了近简并, 相位读数不可信 -> 这是比 min_gap 更好的自证.
    return gamma / np.pi, min(gaps), float(prod_mag ** (1.0 / ntheta))


def part2(v, w, alpha, lams, nlt, ntheta, nmax):
    print("\n" + "=" * 78)
    print("[Part 2] 自由费米子 Resta 极化  gamma_up/pi  (TBC ring, n_theta=%d)"
          % ntheta)
    print(f"  v={v}, w={w}, alpha={alpha:.15f},  lambda_topo={LAM_TOPO:.6f}")
    print("  H1 检验: flip 点是否落在 GM(w_n)=v 的穿越点 (有限链精确零模判据)")
    print("=" * 78)

    for lam in lams:
        print(f"\n  --- lambda = {lam:.3f} ---")
        print(f"  {'N':>4} {'GM/v':>9} {'gam/pi':>8} {'min_gap':>9} {'|det|':>7}"
              f"  {'判'}")
        print("  " + "-" * 54)
        for ncell in nlt:
            if 2 * ncell > nmax:
                continue
            hops, wrap, mm = chain_hops(ncell, v, w, lam, alpha)
            g, gp, pm = resta_free(2 * ncell, hops, wrap, ntheta)
            gmv = mm.geometric_mean_w() / v
            verdict = "topo" if gmv > 1.0 else "triv"
            print(f"  {2*ncell:4d} {gmv:9.4f} {g:8.4f} {gp:9.4f} {pm:7.4f}"
                  f"  {verdict}   (GM>v ? {'YES' if gmv>1 else 'no '})")


def part2_scan(v, w, alpha, nlt, ntheta, nmax, lo, hi, step):
    """每个 L 扫 lambda, 找 gamma/pi 的翻转点, 与 GM(w_n)=v 的穿越点对比。"""
    print("\n" + "=" * 78)
    print("[Part 2b] 翻转点 vs 精确零模判据穿越点")
    print("=" * 78)
    lams = np.arange(lo, hi + 1e-9, step)
    print(f"  {'N':>4} {'lam_flip(gamma)':>16} {'lam_cross(GM=v)':>17} "
          f"{'差':>9}")
    print("  " + "-" * 52)
    for ncell in nlt:
        if 2 * ncell > nmax:
            continue
        vals = []
        for lam in lams:
            hops, wrap, mm = chain_hops(ncell, v, w, lam, alpha)
            g, _, _ = resta_free(2 * ncell, hops, wrap, ntheta)
            vals.append((lam, g, mm.geometric_mean_w() / v))
        # gamma/pi 在 topo 侧为 1, 在 triv 侧为 0
        flip = np.nan
        for i in range(len(vals) - 1):
            a, b = vals[i][1], vals[i + 1][1]
            if (a > 0.5) != (b > 0.5):
                la, lb = vals[i][0], vals[i + 1][0]
                wa, wb = a - 0.5, b - 0.5
                flip = la + (lb - la) * wa / (wa - wb)
                break
        cross = np.nan
        for i in range(len(vals) - 1):
            ga, gb = vals[i][2], vals[i + 1][2]
            if (ga > 1.0) != (gb > 1.0):
                la, lb = vals[i][0], vals[i + 1][0]
                wa, wb = ga - 1.0, gb - 1.0
                cross = la + (lb - la) * wa / (wa - wb)
                break
        print(f"  {2*ncell:4d} {flip:16.4f} {cross:17.4f} {flip-cross:9.4f}")


def diag_convergence(v, w, alpha, nlt, lams, thetas, nmax):
    """gamma/pi 对 theta 网格的收敛性；同时报 |det| 自证量。"""
    print("\n" + "=" * 78)
    print("[Diag] gamma/pi 随 n_theta 的收敛  (格式: gam/pi | |det|)")
    print("=" * 78)
    hdr = " ".join(f"{'nt='+str(t):>13}" for t in thetas)
    print(f"  {'N':>4} {'lam':>6} {hdr}")
    print("  " + "-" * (16 + 14 * len(thetas)))
    for lam in lams:
        for ncell in nlt:
            if 2 * ncell > nmax:
                continue
            hops, wrap, _ = chain_hops(ncell, v, w, lam, alpha)
            cells = []
            for t in thetas:
                g, _, pm = resta_free(2 * ncell, hops, wrap, t)
                cells.append(f"{g:6.3f}|{pm:5.3f}")
            print(f"  {2*ncell:4d} {lam:6.3f} "
                  + " ".join(f"{c:>13}" for c in cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0, choices=[0, 1, 2, 3])
    ap.add_argument("--v", type=float, default=0.7)
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=ALPHA_GOLD)
    ap.add_argument("--ncell1", type=int, default=40)
    ap.add_argument("--nlam", type=int, default=11)
    ap.add_argument("--lam-lo", type=float, default=0.0)
    ap.add_argument("--lam-hi", type=float, default=1.0)
    ap.add_argument("--kappas", type=float, nargs="+", default=[1.0])
    ap.add_argument("--L-list", type=int, nargs="+",
                    default=[10, 20, 40, 80, 160, 320])
    ap.add_argument("--ntheta", type=int, default=41)
    ap.add_argument("--nmax", type=int, default=640)
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--thetas", type=int, nargs="+", default=[41, 81, 161])
    ap.add_argument("--scan-lo", type=float, default=0.86)
    ap.add_argument("--scan-hi", type=float, default=0.97)
    ap.add_argument("--scan-step", type=float, default=0.01)
    ap.add_argument("--lams", type=float, nargs="+",
                    default=[0.50, 0.80, 0.88, 0.90, 0.92, 0.94])
    a = ap.parse_args()

    if a.diag:
        diag_convergence(a.v, a.w, a.alpha, a.L_list, a.lams, a.thetas, a.nmax)
    if a.part in (0, 1):
        part1(a.v, a.w, a.alpha, a.ncell1, a.kappas, a.nlam,
              a.lam_lo, a.lam_hi)
    if a.part in (0, 2):
        part2(a.v, a.w, a.alpha, a.lams, a.L_list, a.ntheta, a.nmax)
        if a.scan:
            part2_scan(a.v, a.w, a.alpha, a.L_list, a.ntheta, a.nmax,
                       a.scan_lo, a.scan_hi, a.scan_step)


if __name__ == "__main__":
    main()
