"""bulk_gap_probe.py -- U!=0 半满下「体激发 vs 边模激发」的判别探针（定义研究）

为什么需要它（2026-10-31）：
    半满下最低激发永远是边模（零模杂化，能量 ~ e^{-L}）。于是所有半满观测量
    （dc, SvN9, docc, dn, dB）测的都是边缘，不是体。问题 A（U 把 lambda_topo 推多少）、
    闸门 2（U=0 与 U!=0 是否同一把尺子）、问题 B 全卡在同一块砖上：
    **U!=0 的体隙到底能不能定义、能不能稳定算出来。**

本脚本不试图算大体系，只回答一个定义问题：
    在 L=8/10/12 的 U!=0 精确谱里，最低的那些激发是「边模定域」还是「体展布」？
    如果能干净分开 => 体隙有可操作定义 => 再谈 DMRG；分不开 => 换问题，别烧机时。

判据（不依赖任何先验标签）：
    对第 k 个本征态，算密度差的绝对质量在两端的占比
        f_edge = sum_{i in 两端窗口} |d rho_i| / sum_i |d rho_i|
    d rho_i = <n_i>_k - <n_i>_0。f_edge ~ 1 => 边模激发；f_edge ~ O(n_edge/L) => 体激发。
    同时打印 d rho 绝对值的峰位，便于人工复核。

用法：
    # 烟测（L=8，秒级）
    python bulk_gap_probe.py --Ls 8 --lams 0.85 --Us 0,0.5 --n-eig 8
    # 正式（L=10,12）
    python bulk_gap_probe.py --Ls 10,12 --lams 0.6,0.8,0.85,0.9 --Us 0.5,1.0 --n-eig 10
"""

import argparse
import numpy as np

from ssh_model import SSHModel
from quspin.operators import hamiltonian

ALPHA = {
    "golden": (np.sqrt(5.0) - 1.0) / 2.0,
    "sqrt2": np.sqrt(2.0) - 1.0,
    "1pi": 1.0 / np.pi,
}


def parse_list(s, cast):
    return [cast(x) for x in str(s).split(",") if x.strip() != ""]


def density_profile(model, vec):
    """<n_i>_up + <n_i>_dn，逐站。用 2L 个对角算符（不建 L^2 关联矩阵）。"""
    L = model.L
    basis = model._basis
    rho = np.empty(L, dtype=np.float64)
    for i in range(L):
        op_up = hamiltonian([["n|", [[1.0, i]]]], [], basis=basis,
                            dtype=np.float64, check_herm=False,
                            check_symm=False, check_pcon=False)
        op_dn = hamiltonian([["|n", [[1.0, i]]]], [], basis=basis,
                            dtype=np.float64, check_herm=False,
                            check_symm=False, check_pcon=False)
        rho[i] = (op_up.expt_value(vec) + op_dn.expt_value(vec)).real
    return rho


def edge_fraction(drho, n_edge):
    """d rho 的绝对质量在两端 n_edge 站窗口内的占比。"""
    L = drho.size
    mask = np.zeros(L, dtype=bool)
    mask[:n_edge] = True
    mask[L - n_edge:] = True
    tot = np.abs(drho).sum()
    if tot < 1e-14:
        return np.nan, 0
    return np.abs(drho[mask]).sum() / tot, int(np.argmax(np.abs(drho))) + 1


def run_point(L, lam, U, alpha_name, n_eig, v, w, phi):
    model = SSHModel.from_quasiperiodic(L, v, w, lam, ALPHA[alpha_name],
                                        phi=phi, U=U)
    model.build_hamiltonian()
    n_edge = max(2, int(round(0.10 * L)))

    try:
        ev, vecs = model.diagonalise(k=min(n_eig, model._basis.Ns))
    except Exception as exc:                                    # noqa: BLE001
        print(f"  !! diagonalise failed: {exc}")
        return

    e0 = ev[0]
    rho0 = density_profile(model, vecs[:, 0])

    print(f"L={L:<3d} U={U:<4g} lam={lam:<5g} alpha={alpha_name:<6s} "
          f"Ns={model._basis.Ns:<8d} n_edge={n_edge}")
    print("  rho0 (ground-state density, mean %.6f):" % rho0.mean())
    print("    " + " ".join(f"{x:.4f}" for x in rho0))
    print("   k    dE          f_edge   argmax|drho|  |drho|max")
    for k in range(len(ev)):
        drho = density_profile(model, vecs[:, k]) - rho0
        f_edge, argmax = edge_fraction(drho, n_edge)
        print(f"   {k}   {ev[k] - e0:>10.3e}   {f_edge:>6.3f}   "
              f"{argmax:>10d}   {np.abs(drho).max():>9.3e}")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ls", type=str, default="8")
    ap.add_argument("--lams", type=str, default="0.85")
    ap.add_argument("--Us", type=str, default="0,0.5")
    ap.add_argument("--alphas", type=str, default="golden")
    ap.add_argument("--n-eig", dest="n_eig", type=int, default=8)
    ap.add_argument("--v", type=float, default=0.7)
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--phi", type=float, default=0.0)
    a = ap.parse_args()

    Ls = parse_list(a.Ls, int)
    lams = parse_list(a.lams, float)
    Us = parse_list(a.Us, float)
    alphas = [s.strip() for s in a.alphas.split(",") if s.strip()]

    print("bulk_gap_probe: f_edge ~ 1 => edge-mode excitation; "
          "~ n_edge/L => bulk excitation\n")
    for L in Ls:
        for U in Us:
            for lam in lams:
                for al in alphas:
                    run_point(L, lam, U, al, a.n_eig, a.v, a.w, a.phi)


if __name__ == "__main__":
    main()
