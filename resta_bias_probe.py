# -*- coding: utf-8 -*-
r"""U=0 自由费米子：Resta 翻转点的**精确**有限尺寸偏置

关键恒等（环上）：
  二分环（2*ncell 格点, ncell 个胞）手征对称 ⇒ H = [[0, h], [h^dag, 0]]，
  谱成 ±ε_k 对，且 ε_k = σ_k(h)（h 的奇异值）。
  半满能隙 = 2*σ_min(h)  ⇒  **能隙闭合 ⟺ det h = 0**。
  而 Resta 极化 gamma/pi 在有隙时是拓扑不变量，只能在能隙闭合处跳变。
  ⇒ **gamma/pi 的翻转点 lambda*(ncell) 精确等于 det h(lambda) = 0 的根。**

于是有限尺寸偏置 lambda*(ncell) - lambda_topo 可以精确算到机器精度，
不用任何外推、不用 theta 回路。这是 gamma_up 这把尺子唯一还没测过的东西。

输出：
  1) 逐 ncell 的精确 lambda*，与 lambda_topo 的差；
  2) 与"开链零模判据" GM(w_n) > v 的穿越点对比（两者是不同的有限尺寸对象）；
  3) 逐 ncell 的 gamma/pi 在 lambda* 两侧的实测值（确认确实在那里跳）。

用法:
  python resta_bias_probe.py
  python resta_bias_probe.py --cells 5 8 16 25 40 60 100
  python resta_bias_probe.py --check      # 额外做 theta 回路验证
"""

import argparse
import numpy as np

from ssh_model import SSHModel

ALPHA_GOLD = 0.6180339887498949
LAM_TOPO = 0.916515139  # sqrt(1-(2v/w-1)^2), v=0.7, w=1.0


# ──────────────────────────────────────────────────────────────────
def ring_bonds(ncell, v, w, lam, alpha, phi=0.0):
    m = SSHModel.from_quasiperiodic(2 * ncell, v, w, lam, alpha, phi=phi)
    return np.asarray(m._tbc_hopping_amplitudes(), float), m


def obc_gm_ratio(ncell, v, w, lam, alpha, phi=0.0):
    m = SSHModel.from_quasiperiodic(2 * ncell, v, w, lam, alpha, phi=phi)
    return m.geometric_mean_w() / v


def build_ring(ncell, bonds, theta=0.0):
    n = 2 * ncell
    cplx = abs(theta) > 1e-14
    H = np.zeros((n, n), dtype=complex if cplx else float)
    for i in range(n):
        j = (i + 1) % n
        ph = np.exp(1j * theta) if (cplx and i == n - 1) else 1.0
        H[i, j] = -bonds[i] * ph
        H[j, i] = -bonds[i] * np.conj(ph)
    return H


def offdiag_block(ncell, bonds, theta=0.0):
    H = build_ring(ncell, bonds, theta)
    A = np.arange(0, 2 * ncell, 2)
    B = np.arange(1, 2 * ncell, 2)
    return H[np.ix_(A, B)]


def sigma_min(ncell, v, w, lam, alpha, phi=0.0):
    bonds, _ = ring_bonds(ncell, v, w, lam, alpha, phi)
    h = offdiag_block(ncell, bonds)
    return float(np.linalg.svd(h, compute_uv=False).min())


def find_gap_closing(ncell, v, w, alpha, phi=0.0,
                     lo=0.80, hi=0.995, coarse=0.002, tol=1e-12):
    """在 [lo, hi] 里找 sigma_min(h) 的零点（能隙闭合点）。"""
    grid = np.arange(lo, hi + 1e-12, coarse)
    vals = np.array([sigma_min(ncell, v, w, l, alpha, phi) for l in grid])
    k = int(np.argmin(vals))
    # 围绕最小值做三分法（sigma_min 在零点附近是光滑的 V 形/二次谷）
    a = grid[max(k - 2, 0)]
    b = grid[min(k + 2, len(grid) - 1)]
    gr = (np.sqrt(5.0) - 1.0) / 2.0
    c, d = b - gr * (b - a), a + gr * (b - a)
    for _ in range(200):
        if b - a < tol:
            break
        if sigma_min(ncell, v, w, c, alpha, phi) < \
                sigma_min(ncell, v, w, d, alpha, phi):
            b, d = d, c
            c = b - gr * (b - a)
        else:
            a, c = c, d
            d = a + gr * (b - a)
    lam_star = 0.5 * (a + b)
    return lam_star, sigma_min(ncell, v, w, lam_star, alpha, phi), vals.min()


def resta_phase(ncell, v, w, lam, alpha, phi=0.0, ntheta=161):
    """gamma/pi 与 |det| 自证量（Slater 行列式）。"""
    bonds, _ = ring_bonds(ncell, v, w, lam, alpha, phi)
    occs = []
    for k in range(ntheta):
        th = 2.0 * np.pi * k / ntheta
        ev, V = np.linalg.eigh(build_ring(ncell, bonds, th))
        occs.append(V[:, :ncell])
    ang, pm = 0.0, 1.0
    for k in range(ntheta):
        O = occs[k].conj().T @ occs[(k + 1) % ntheta]
        d = np.linalg.det(O)
        ang += float(np.angle(d))
        pm *= abs(d)
    g = float(np.mod(-ang, 2.0 * np.pi)) / np.pi
    return (0.0 if abs(g - 2.0) < 1e-6 else g), float(pm ** (1.0 / ntheta))


def mesh_scan(ncell, v, w, alpha, phi, nthetas, lo, hi, step):
    """同一个 ncell，不同 theta 网格数下 gamma/pi 的翻转点。"""
    print("\n" + "=" * 86)
    print(f"[网格扫描] ncell={ncell} (N={2*ncell} 格点)：翻转点 vs n_theta")
    print("=" * 86)
    lams = np.arange(lo, hi + 1e-12, step)
    print(f"  {'n_theta':>8} {'翻转点':>10} {'区间宽':>8}  {'lam*精确':>10} {'差':>9}")
    print("  " + "-" * 52)
    ls_exact, sm, _ = find_gap_closing(ncell, v, w, alpha, phi)
    for nt in nthetas:
        prev = None
        flip, width = np.nan, np.nan
        for lam in lams:
            g, _ = resta_phase(ncell, v, w, lam, alpha, phi, nt)
            if prev is not None and prev[1] > 0.5 and g < 0.5:
                flip = 0.5 * (prev[0] + lam)
                width = lam - prev[0]
                break
            prev = (lam, g)
        print(f"  {nt:8d} {flip:10.4f} {width:8.4f}  {ls_exact:10.5f} "
              f"{flip-ls_exact:9.4f}")


def zl_resta(ncell, v, w, lam, alpha, phi=0.0):
    """不扭相的 Resta 极化：<Z_L> = <exp(i 2pi/L sum x_i n_i)>。

    Z_L 是对角一体算符 => Gaussian 态下
        <Z> = det[(I - C) + C @ diag(e^{i 2pi x/L})],  C = 占据投影子
    返回 (|Z|, P)，P = Im ln<Z> / 2pi 取 [0,1)。拓扑侧应给 P ~ 1/2，平庸侧 ~0。
    |Z| 是自证量：远离相变应 -> 1。
    """
    bonds, _ = ring_bonds(ncell, v, w, lam, alpha, phi)
    n = 2 * ncell
    H = build_ring(ncell, bonds, 0.0)
    ev, V = np.linalg.eigh(H)
    occ = V[:, :ncell]
    C = occ @ occ.conj().T
    x = np.arange(n)
    U = np.diag(np.exp(2j * np.pi * x / n))
    z = np.linalg.det((np.eye(n) - C) + C @ U)
    P = float(np.mod(np.angle(z) / (2.0 * np.pi), 1.0))
    return float(np.abs(z)), P


def zl_scan(cells, v, w, alpha, phi, lo, hi, step):
    """扫描 <Z_L> 的翻转点，与扭相回路的已知表对比。"""
    ref = {5: 0.8625, 8: 0.9425, 10: 0.9025, 16: 0.9425, 20: 0.9325,
           25: 0.9475, 32: 0.9225, 40: 0.9225, 60: 0.9125}
    print("\n" + "=" * 86)
    print("[Z_L] 不扭相 Resta 极化：翻转点 vs 扭相回路（已知表）")
    print("=" * 86)
    lams = np.arange(lo, hi + 1e-12, step)
    print(f"  {'胞':>4} {'N':>5} {'翻转点':>9} {'扭相回路':>10} {'差':>8} "
          f"{'|Z|@下侧':>9} {'|Z|@上侧':>9}")
    print("  " + "-" * 62)
    for nc in cells:
        prev = None
        flip, zmag = np.nan, (np.nan, np.nan)
        for lam in lams:
            za, P = zl_resta(nc, v, w, lam, alpha, phi)
            cur = (lam, P, za)
            if prev is not None:
                d0, d1 = prev[1] - 0.5, P - 0.5
                if d0 * d1 < 0.0:
                    flip = prev[0] + (lam - prev[0]) * d0 / (d0 - d1)
                    zmag = (prev[2], za)
                    break
            prev = cur
        r = ref.get(nc, np.nan)
        print(f"  {nc:4d} {2*nc:5d} {flip:9.4f} {r:10.4f} {flip-r:8.4f} "
              f"{zmag[0]:9.4f} {zmag[1]:9.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v", type=float, default=0.7)
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=ALPHA_GOLD)
    ap.add_argument("--phi", type=float, default=0.0)
    ap.add_argument("--cells", type=int, nargs="+",
                    default=[5, 8, 10, 16, 20, 25, 32, 40, 50, 60, 80, 120])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--zl", action="store_true")
    ap.add_argument("--zl-cells", type=int, nargs="+",
                    default=[5, 10, 16, 25, 40, 60])
    ap.add_argument("--zl-lo", type=float, default=0.80)
    ap.add_argument("--zl-hi", type=float, default=0.99)
    ap.add_argument("--zl-step", type=float, default=0.005)
    ap.add_argument("--mesh", action="store_true")
    ap.add_argument("--mesh-cells", type=int, nargs="+", default=[5, 10])
    ap.add_argument("--mesh-thetas", type=int, nargs="+",
                    default=[41, 81, 161, 321])
    ap.add_argument("--mesh-lo", type=float, default=0.80)
    ap.add_argument("--mesh-hi", type=float, default=0.98)
    ap.add_argument("--mesh-step", type=float, default=0.005)
    ap.add_argument("--ntheta", type=int, default=161)
    a = ap.parse_args()

    if a.zl:
        zl_scan(a.zl_cells, a.v, a.w, a.alpha, a.phi,
                a.zl_lo, a.zl_hi, a.zl_step)
        return
    if a.mesh:
        for nc in a.mesh_cells:
            mesh_scan(nc, a.v, a.w, a.alpha, a.phi, a.mesh_thetas,
                      a.mesh_lo, a.mesh_hi, a.mesh_step)
        return

    print("=" * 86)
    print("U=0 自由费米子：Resta 翻转点 = 环能隙闭合点 det h = 0  （精确，无外推）")
    print(f"  v={a.v}, w={a.w}, alpha={a.alpha:.15f}, phi={a.phi}")
    print(f"  精确解析边界 lambda_topo = sqrt(1-(2v/w-1)^2) = {LAM_TOPO:.6f}")
    print("=" * 86)
    hdr = (f"  {'N格点':>6} {'胞':>4} {'lam*':>10} {'lam*-ltopo':>11} "
           f"{'sig_min*':>9} {'GM/v@lam*':>10}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    rows = []
    for nc in a.cells:
        ls, sm, _ = find_gap_closing(nc, a.v, a.w, a.alpha, a.phi)
        gm = obc_gm_ratio(nc, a.v, a.w, ls, a.alpha, a.phi)
        rows.append((2 * nc, nc, ls, sm, gm))
        print(f"  {2*nc:6d} {nc:4d} {ls:10.6f} {ls-LAM_TOPO:11.6f} "
              f"{sm:9.2e} {gm:10.4f}")

    if a.check:
        print("\n" + "=" * 86)
        print("[验证] 在 lam* 两侧实测 gamma/pi  (确认跳变点确实是 lam*)")
        print("=" * 86)
        print(f"  {'N':>5} {'lam*-d':>9} {'g/pi':>6} {'|det|':>6}   "
              f"{'lam*+d':>9} {'g/pi':>6} {'|det|':>6}")
        for (N, nc, ls, sm, gm) in rows:
            d = 2e-3
            g1, p1 = resta_phase(nc, a.v, a.w, ls - d, a.alpha, a.phi, a.ntheta)
            g2, p2 = resta_phase(nc, a.v, a.w, ls + d, a.alpha, a.phi, a.ntheta)
            mark = "OK" if (g1 > 0.5 and g2 < 0.5) else "??"
            print(f"  {N:5d} {ls-d:9.5f} {g1:6.3f} {p1:6.3f}   "
                  f"{ls+d:9.5f} {g2:6.3f} {p2:6.3f}  {mark}")

    print("\n" + "=" * 86)
    print("[偏置律] d(ncell) = lam*(ncell) - lam_topo ；拟合 d ~ a/ncell^p")
    print("=" * 86)
    d = np.array([r[2] - LAM_TOPO for r in rows[:-1] if abs(r[2] - LAM_TOPO) > 1e-9])
    nc = np.array([float(r[1]) for r in rows[:-1] if abs(r[2] - LAM_TOPO) > 1e-9])
    if d.size >= 3 and np.all(d > 0):
        p, lc = np.polyfit(np.log(nc), np.log(d), 1)
        print(f"  纯幂律拟合: d ~ {np.exp(lc):.4g} * ncell^({p:.3f})")
    if d.size >= 3:
        p1, c1 = np.polyfit(1.0 / nc, d, 1)
        res = d - (p1 / nc + c1)
        print(f"  1/ncell 拟合: d = {c1:+.5f} + {p1:+.4f}/ncell   "
              f"(残差 rms {np.sqrt(np.mean(res**2)):.2e}, 极限 {c1:+.5f})")
    print(f"  {'胞数':>5} {'nsite':>6} {'lam* - ltopo':>13} "
          f"{'x100':>8}  DMRG 对应 L")
    for (N, nc2, ls, sm, gm) in rows:
        print(f"  {nc2:5d} {N:6d} {ls-LAM_TOPO:13.6f} "
              f"{100*(ls-LAM_TOPO):8.3f}  L={N}")


if __name__ == "__main__":
    main()
