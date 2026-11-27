# -*- coding: utf-8 -*-
r"""zl_mb_probe.py -- 多体版「不扭相 Resta 极化」<Z_L>（一次对角化代替 161 次扭相）

为什么
------
`mb_berry_probe.py` 的 gamma_up 要对扭相 theta 做一整圈（n_theta 次对角化），
L>=32 时负担不起。Resta 的另一个等价定义只需要**一个**基态：

    Z_L = exp(i 2pi/L * sum_i x_i n_i),   P = Im ln<Z_L> / 2pi

Z_L 在 Fock 基里是**对角**的 => <Z> = sum_s |psi_s|^2 exp(i phi_s)，
成本 O(Ns)，比任何可观测量都便宜。U=0 的自由费米子侧已验证：
ncell = 10/16/40/60 时它给出的翻转点与扭相回路**完全一致**（差 0.0000），
ncell=5/25 不一致且此时 |<Z>| = 0.004/0.030 => **|<Z>| 是自证量，阈值取 0.1**。
（见 resta_bias_probe.py --zl）

用法
----
  # 闸门：U=0 下必须复现 0.8625（L=10 的已知值）
  python zl_mb_probe.py --Ls 10 --Us 0 --lam-lo 0.80 --lam-hi 0.95 --lam-step 0.005
  # 通过后直接上相互作用（这才是问题 A 的第一个数）
  python zl_mb_probe.py --Ls 10 --Us 0,0.5 --lam-lo 0.80 --lam-hi 0.95 --lam-step 0.005

判据
----
  |<Z>| < 0.1  => 该点读数不可信（NULL）
  翻转点 = P 穿过 0.5 的位置；两侧 |<Z>| 都 >=0.1 才报
  问题 A 的数 = lam_flip(U) - lam_flip(0)（**同一 L**），不是 lam_flip 本身
"""

import argparse
import numpy as np

from ssh_model import SSHModel
from mb_berry_probe import ALPHA, gs_and_gap, parse_list


def _states(basis):
    st = getattr(basis, "states", None)
    if st is None:
        st = basis._get_states()
    return np.asarray(st, dtype=np.int64)


def occ_weights(basis, L):
    """每个 Fock 态的总占据数加权和 sum_i i*n_i （int64, Ns 长）。"""
    st = _states(basis)
    mask = (1 << L) - 1
    up = st & mask
    dn = (st >> L) & mask
    x = np.arange(L, dtype=np.int64)
    tot = np.zeros(st.shape[0], dtype=np.int64)
    for i in range(L):
        tot += i * (((up >> i) & 1) + ((dn >> i) & 1))
    return tot


def zl_mb(model, spin="up"):
    """返回 (|<Z>|, P, minGap)。P in [0,1)，拓扑侧 ~0.5，平庸侧 ~0。"""
    g, _e0, gap = gs_and_gap(model, 0.0, spin)
    L = model.L
    tot = occ_weights(model._basis, L)
    phi = (2.0 * np.pi / L) * tot.astype(np.float64)
    w = np.abs(g) ** 2
    z = np.sum(w * np.exp(1j * phi))
    P = float(np.mod(np.angle(z) / (2.0 * np.pi), 1.0))
    return float(np.abs(z)), P, gap


def flip_point(L, U, v, w, alpha, phi, lo, hi, step):
    lams = np.arange(lo, hi + 1e-12, step)
    rows = []
    for lam in lams:
        m = SSHModel.from_quasiperiodic(L, v, w, lam, alpha, phi=phi, U=U)
        za, P, gap = zl_mb(m)
        rows.append((lam, za, P, gap))
    flip, cross = np.nan, None
    for i in range(len(rows) - 1):
        d0, d1 = rows[i][2] - 0.5, rows[i + 1][2] - 0.5
        if d0 * d1 < 0.0:
            la, lb = rows[i][0], rows[i + 1][0]
            flip = la + (lb - la) * d0 / (d0 - d1)
            cross = (rows[i], rows[i + 1])
            break
    return flip, cross, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ls", type=str, default="10")
    ap.add_argument("--Us", type=str, default="0")
    ap.add_argument("--lam-lo", type=float, default=0.80)
    ap.add_argument("--lam-hi", type=float, default=0.95)
    ap.add_argument("--lam-step", type=float, default=0.005)
    ap.add_argument("--alpha", type=str, default="golden")
    ap.add_argument("--v", type=float, default=0.7)
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--phi", type=float, default=0.0)
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--zmin", type=float, default=0.1)
    a = ap.parse_args()

    Ls = parse_list(a.Ls, int)
    Us = parse_list(a.Us, float)
    alpha = ALPHA[a.alpha] if a.alpha in ALPHA else float(a.alpha)

    print(f"zl_mb_probe: alpha={a.alpha}({alpha:.10f}) v={a.v} w={a.w} phi={a.phi}")
    print(f"lambda_topo(closed form) = 0.916515139 ; zmin = {a.zmin}")
    print(f"{'L':>3} {'U':>5} {'lam_flip':>9} {'|<Z>|下':>8} {'|<Z>|上':>8} "
          f"{'minGap':>9}  判")

    for L in Ls:
        for U in Us:
            flip, cross, rows = flip_point(
                L, U, a.v, a.w, alpha, a.phi,
                a.lam_lo, a.lam_hi, a.lam_step)
            if a.table:
                print(f"  --- L={L} U={U} 全表 ---")
                for (lam, za, P, gap) in rows:
                    print(f"    {lam:6.3f} |Z|={za:7.4f} P={P:7.4f} gap={gap:9.2e}")
            if cross is None:
                print(f"{L:>3} {U:>5g} {'no-flip':>9} {'-':>8} {'-':>8} "
                      f"{'-':>9}  区间内无 0.5 穿越")
                continue
            za = min(cross[0][1], cross[1][1])
            gmin = min(cross[0][3], cross[1][3])
            ok = "OK" if za >= a.zmin else "NULL(|Z|小)"
            print(f"{L:>3} {U:>5g} {flip:>9.4f} {cross[0][1]:>8.4f} "
                  f"{cross[1][1]:>8.4f} {gmin:>9.2e}  {ok}")

    print("\n问题 A 的数 = lam_flip(U) - lam_flip(0)（同一 L）。"
          "U=0 的 L=10 真值 = 0.8625（自由费米子，扭相回路 161 点）。")


if __name__ == "__main__":
    main()
