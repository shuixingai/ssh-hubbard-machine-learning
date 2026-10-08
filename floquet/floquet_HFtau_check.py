#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
floquet_HFtau_check.py —— H_F 的时间原点 tau：哪个 tau 给出**手征**的有效哈密顿量，
                          以及"该喂哪个矩阵进 build_tbc_hamiltonian / mb_berry"
================================================================================
## 结论（本脚本逐条核验）
设原框架 H(t) = H_0 + D cos(Omega t)，旋转框架 W(t) = exp(-i D sin(Om t)/Om)，
U_F(tau) := U(tau+T, tau)，H_F(tau) := i ln U_F(tau)/T。
    W(t) 周期 => U_F^原(tau) = W(tau) U_F^rot(tau) W(tau)^{-1}
    W(T/4) = exp(-i D/Om)   （**恰好是规范变换**，D = diag(V_i) 对角）
    且 U_F(tau) = U(tau,0) U_F(0) U(tau,0)^{-1}  =>  **H_F(tau) 的谱与 tau 无关**

由手征条件 Gamma H(t) Gamma = -H(T/2-t) 可得
    Gamma U_F(tau) Gamma = U_F(T/2 - tau)^{-1}
=> 只有 tau = T/4, 3T/4 才有 Gamma U_F Gamma = U_F^{-1}，即 H_F(tau) 是 SLS-odd。

再算旋转框架里 Omega_2 的**精确闭式**（I(m,n) 三类非零，n=-m 类恒零）：
    H_F^rot(tau) ⊃ (1/Om) sum_{m!=0} e^{i m Om tau} [h~^{(0)}, h~^{(m)}]/m
tau = T/4 时 e^{i m pi/2} = i^m，与 [h~^{(0)},h~^{(-m)}] = (-1)^m [h~^{(0)},h~^{(m)}]
成对相消 => 该项**恒为零**。于是
    H_F^rot(T/4) = h~^{(0)} + O(Om^-3) = H_0 - K_2/(4 Om^2) + O(Om^-3)     [纯 J_0，SLS-odd]
    H_F^原(T/4) = e^{-iD/Om} H_F^rot(T/4) e^{+iD/Om}
                = H_0 - i K_1/Om - 3 K_2/(4 Om^2) + O(Om^-3)   [含规范相位]
其中 K_1 = [D,H_0]，K_2 = [D,[D,H_0]]（**都是纯最近邻**）。
而
    H_F^rot(0) = H_F^原(0) = H_0 + ( [H_0,K_1] - K_2/4 )/Om^2 + O(Om^-4)   [**非手征**]

## 对 T2 的含义（最重要）
* H_F^rot(0) 的 SLS-even 部分 [H_0,K_1]（在位的 sigma_z + 交替次近邻，即 §3.3.7 E
  测到的 5.96 / 2.80）**在 H_0 的本征基下对角为零**：
      <n|[H_0,K_1]|n> = (E_n - E_n) <n|K_1|n> = 0
  => 它对**准能谱无一级效应**（一级 = Om^-2 阶），不移动相边界、不影响 Z2。
* 物理的（规范不变的）有效哈密顿量在 Om^-2 阶**就是 J_0 键重整化**：
      H_F^rot(T/4) = H_0 - K_2/(4 Om^2)    <=>  t_ij -> t_ij J_0((V_i-V_j)/Om)
  与小节 §3.3.6 实测「Berry 相位跳变落在 H_eff = J_0 预言」**一致**。
* 因此"把 H_F^{闭式} 一行塞进 build_tbc_hamiltonian"是**陷阱**：
  塞 H_F^原(0) 会得到一个**非手征**哈密顿量 => Z2 无保护 => Berry 相位只会漂，
  会被误读成"Floquet 标签不良定义"。正确的静态对象是 **H_F^rot(T/4)**（手征）。

用法
--------------------------------------------------------------------------------
    python floquet_HFtau_check.py
    python floquet_HFtau_check.py --L 6 --t1 0.7 --t2 1.0 --V 6.0 --Om 80
"""
import argparse
import sys

import os
import sys

import numpy as np
from scipy.linalg import expm, schur
from scipy.special import jv

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from floquet_ssh_probe import build_ssh, site_profiles

LOG = []
FAILS = []


def say(s=""):
    print(s)
    LOG.append(s)


def check(cond, msg, tol_msg=""):
    if not cond:
        FAILS.append(msg)
        say(f"      [!!] {msg}")
    return cond


# ---------------------------------------------------------------------------
def u_shift(H0, Vd, Om, frac, nsteps):
    T = 2.0 * np.pi / Om
    dt = T / nsteps
    t0 = frac * T
    dg = np.diag_indices_from(H0)
    U = np.eye(H0.shape[0], dtype=complex)
    for m in range(nsteps):
        H = H0.copy()
        H[dg] += Vd * np.cos(Om * (t0 + (m + 0.5) * dt))
        U = expm(-1j * dt * H) @ U
    return U


def logu(U, T):
    Tm, Z = schur(U, output="complex")
    return -Z @ np.diag(np.angle(np.diag(Tm))) @ Z.conj().T / T


def rot_frame(H_orig, Vd, Om, frac):
    """H_F^rot(tau) = W(tau)^{-1} H_F^原(tau) W(tau)，W = exp(-i D sin(Om t)/Om)。"""
    W = np.diag(np.exp(-1j * Vd * np.sin(Om * frac * 2.0 * np.pi / Om) / Om))
    return W.conj().T @ H_orig @ W


def chirality(Gam, M):
    return float(np.max(np.abs(Gam @ M @ Gam + M)))


def build_ssh_pbc(L, t1, t2, theta):
    N = 2 * L
    H = np.zeros((N, N), dtype=complex)
    for n in range(L):
        H[2 * n, 2 * n + 1] += t1
        H[2 * n + 1, 2 * n] += t1
    for n in range(L - 1):
        H[2 * n + 2, 2 * n + 1] += t2
        H[2 * n + 1, 2 * n + 2] += t2
    H[0, N - 1] += t2 * np.exp(1j * theta)
    H[N - 1, 0] += t2 * np.exp(-1j * theta)
    return H


def berry_phase(hfun, ntheta=41):
    """占据子空间（填最低 N/2 态 = 下带）沿通量环的 Zak/Berry 相位。

    ★ v22 修正（根因已定位）：**必须累乘原始复 det，最后只取一次 angle**：
          prod *= det(<Psi_j|Psi_{j+1}>)     然后  gamma = -angle(prod)
    ⚠️ **不要**逐点累加 `np.log(slogdet 的 sign)` —— 那是**逐区间主值分支**，
       会引入伪 2*pi 甚至符号错误。同矩阵三路对比实测：
           项目 sp_zak_phase   : L=2/3/4 全给 ±pi / 0              ✓
           复刻项目写法        : 与上者逐位一致                    ✓
           本函数旧实现        : L=3 给 0.5, L=4 给 0.098          ✗
       其中 L=2 的差异只是 pi 与 -pi（mod 2pi 等价），L=3/4 是真错。
       详见主文档 §3.3.8 F。对照脚本：`data_creation/berry_tbc_contrast_check.py`。
    """
    st = []
    for j in range(ntheta):
        th = 2.0 * np.pi * j / ntheta
        _, v = np.linalg.eigh(hfun(th))
        st.append(v[:, : v.shape[0] // 2].T)      # 行向量，填下带
    prod = 1.0 + 0.0j
    for j in range(ntheta):
        O = st[j] @ st[(j + 1) % ntheta].conj().T
        prod *= np.linalg.det(O)
    g = -np.angle(prod)
    return float((g + np.pi) % (2.0 * np.pi) - np.pi)


def sect(M, dist, nmax=4):
    return [float(np.max(np.abs(M[dist == d]))) if np.any(dist == d) else 0.0
            for d in range(nmax)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=6)
    ap.add_argument("--t1", type=float, default=0.7)
    ap.add_argument("--t2", type=float, default=1.0)
    ap.add_argument("--V", type=float, default=6.0)
    ap.add_argument("--Om", type=float, default=20.0)
    args = ap.parse_args()

    L, t1, t2, V, Om = args.L, args.t1, args.t2, args.V, args.Om
    N = 2 * L
    H0 = build_ssh(L, t1, t2)
    dist = np.abs(np.subtract.outer(np.arange(N), np.arange(N)))
    Gam = np.diag((-1.0) ** np.arange(N)).astype(complex)

    say("=" * 94)
    say("H_F 的时间原点 tau 与「喂给 mb_berry 的到底是哪个矩阵」")
    say("=" * 94)
    say(f"  L = {L} (2L = {N})   t1 = {t1}  t2 = {t2}  V = {V}  Omega = {Om}")
    say(f"  H_0 手征性: max|Gamma H_0 Gamma + H_0| = {chirality(Gam, H0):.2e}")

    # =====================================================================
    say("\n" + "=" * 94)
    say("A  哪个 tau 给出 SLS-odd 的 H_F？（预测：只有 tau/T = 0.25, 0.75）")
    say("=" * 94)
    for kind in ("staggered", "cell_alt", "quasi"):
        Vd = site_profiles(L, kind, V)
        say(f"\n  --- {kind} ---")
        say(f"    {'tau/T':>7s} {'手征残差':>12s} | {'Om^2*(H_F^原-H_0) 各距离 max':^44s}")
        say(f"    {'':>7s} {'':>12s} | {'d=0':>10s} {'d=1':>10s} {'d=2':>10s} {'d=3':>10s}")
        for f in (0.0, 0.125, 0.25, 0.375, 0.5, 0.75):
            hf = logu(u_shift(H0, Vd, Om, f, max(600, int(600 * Om / 20.0))),
                      2.0 * np.pi / Om)
            s = [x * Om**2 for x in sect(hf - H0, dist, 4)]
            cr = chirality(Gam, hf)
            mk = "  <== 手征" if f in (0.25, 0.75) else ""
            say(f"    {f:7.3f} {cr:12.3e} | {s[0]:10.4f} {s[1]:10.4f} {s[2]:10.4f} "
                f"{s[3]:10.4f}{mk}")
            if f in (0.25, 0.75):
                check(cr < 1e-9, f"A {kind} tau/T={f}: 手征残差 {cr:.2e} 应~0")
            else:
                check(cr > 1e-4, f"A {kind} tau/T={f}: 竟然手征 ({cr:.2e})")

    # =====================================================================
    say("\n" + "=" * 94)
    say("B  闭式核验：H_F^rot(T/4) 应 = H_0 - K_2/(4 Om^2)（纯 J_0，SLS-odd，无 Omega^-1）")
    say("   H_F^rot(0)  应 = H_0 + ([H_0,K_1] - K_2/4)/Om^2  （非手征）")
    say("   两者谱应相同（相差 [H_0,K_1]，其在 H_0 本征基下对角为零）")
    say("=" * 94)
    for kind in ("staggered", "cell_alt", "quasi"):
        Vd = site_profiles(L, kind, V)
        D = np.diag(Vd.astype(complex))
        K1 = D @ H0 - H0 @ D
        K2 = D @ K1 - K1 @ D
        say(f"\n  --- {kind} ---")
        say(f"    K_1 只含最近邻 (max|距离!=1|) = {np.max(np.abs(K1[dist != 1])):.2e}"
            f"    K_2 只含最近邻 = {np.max(np.abs(K2[dist >= 2])):.2e}")
        say(f"    [H_0,K_1] 在 H_0 本征基的对角 max = "
            f"{np.max(np.abs(np.diag(_eig(H0).conj().T @ (H0 @ K1 - K1 @ H0) @ _eig(H0)))):.2e}"
            f"   （应为 ~0 => 对谱无一级效应）")
        res = {0.0: [], 0.25: []}
        for Omx in (40.0, 80.0, 160.0, 320.0):
            Tx = 2.0 * np.pi / Omx
            nst = max(600, int(600 * Omx / 20.0))
            for f in (0.0, 0.25):
                hfo = logu(u_shift(H0, Vd, Omx, f, nst), Tx)
                hfr = rot_frame(hfo, Vd, Omx, f)
                if f == 0.25:
                    pred = H0 - K2 / (4 * Omx**2)
                else:
                    pred = H0 + (H0 @ K1 - K1 @ H0 - 0.25 * K2) / Omx**2
                res[f].append(float(np.max(np.abs(hfr - pred))))
        for f in (0.0, 0.25):
            nm = {0.0: "H_F^rot(0)  ", 0.25: "H_F^rot(T/4)"}[f]
            say(f"    {nm}  |闭式 - 精确| = "
                + "  ".join(f"{x:.2e}" for x in res[f])
                + "   (乘 Om^2: " + "  ".join(f"{x*Omx**2:.2e}" for x, Omx
                                              in zip(res[f], (40., 80., 160., 320.)))
                + ")")
        # tau=T/4 的谱与 tau=0 的谱应一致
        Omx = 80.0
        Tx = 2.0 * np.pi / Omx
        a = np.sort(np.linalg.eigvalsh(rot_frame(logu(u_shift(H0, Vd, Omx, 0.25, 2400), Tx),
                                                 Vd, Omx, 0.25)))
        b = np.sort(np.linalg.eigvalsh(rot_frame(logu(u_shift(H0, Vd, Omx, 0.0, 2400), Tx),
                                                 Vd, Omx, 0.0)))
        say(f"    max|谱(H_F^rot(T/4)) - 谱(H_F^rot(0))| = {np.max(np.abs(a-b)):.3e}"
            f"   x Om^2 = {np.max(np.abs(a-b))*Omx**2:.3e}   (=> 谱在 Om^-2 阶相同)")
        check(np.max(np.abs(a - b)) * Omx**2 < 1e-2,
              f"B {kind}: 两个原点的谱在 Om^-2 阶不一致")
        # 残差标度：tau=0 应 ~ Om^-4（定理1）；tau=T/4 应 ~ Om^-3（tau 随 Om 变，破坏偶性）
        oms = (40.0, 80.0, 160.0, 320.0)
        c4 = [r * o**4 for r, o in zip(res[0.0], oms)]
        c3 = [r * o**3 for r, o in zip(res[0.25], oms)]
        say(f"    tau=0   残差 x Om^4 = {[round(x,1) for x in c4]}   (应收敛 => Om^-4)")
        say(f"    tau=T/4 残差 x Om^3 = {[round(x,1) for x in c3]}   (应收敛 => Om^-3)")
        check(abs(c4[-1] / c4[-2] - 1.0) < 0.05,
              f"B {kind}: H_F^rot(0) 残差标度不是 Om^-4 (比值 {c4[-1]/c4[-2]:.3f})")
        check(abs(c3[-1] / c3[-2] - 1.0) < 0.05,
              f"B {kind}: H_F^rot(T/4) 残差标度不是 Om^-3 (比值 {c3[-1]/c3[-2]:.3f})")

    # =====================================================================
    say("\n" + "=" * 94)
    say("C  单粒子通量 Berry 相位（PBC，填最低 N/2 态）—— 谁量子化到 0/pi？")
    say("   ★ v22：本节的 berry_phase 已修正（累乘原始复 det、最后取一次 angle）。")
    say("   同矩阵三路对比：项目 sp_zak_phase 与修正后实现逐位一致；旧实现 L=3/4 是错的。")
    say("   对照脚本：data_creation/berry_tbc_contrast_check.py")
    say("=" * 94)
    kind = "cell_alt"
    VdL = site_profiles(L, kind, V)
    j0 = float(jv(0, 2.0 * V / Om))
    say(f"  剖面 = {kind}   Omega = {Om}   V = {V}   =>  J_0(2V/Om) = {j0:.6f}")
    say(f"  H_eff 预言边界 t1* = t2*J_0 = {t2*j0:.6f}   静态模型边界 t1* = t2 = {t2}")
    nstL = max(600, int(600 * Om / 20.0))
    TL = 2.0 * np.pi / Om
    t1s = [0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.905, 0.91, 0.915, 0.92, 0.95, 1.00, 1.05]
    say("")
    say("  ⚠️ |G|/pi 的符号（+pi 与 -pi）无意义（mod 2pi 等价，np.angle 的噪声决定符号）")
    say("     => 下表已归约：topo = |G| 接近 pi；triv = |G| 接近 0；'?' = 不可归位")
    say(f"  {'t1':>7s} {'H_0(静态)':>12s} {'H_eff(J_0)':>12s} {'H_F^rot(T/4)':>14s}"
        f" {'H_F^rot(0)':>13s}")
    gp = {"H0": [], "Heff": [], "T4": [], "T0": []}
    for tv in t1s:
        g0 = berry_phase(lambda th: build_ssh_pbc(L, tv, t2, th))

        def heff_h(th):
            M = build_ssh_pbc(L, tv, t2 * j0, th)
            return M
        gj = berry_phase(heff_h)
        gT4 = berry_phase(lambda th: rot_frame(
            logu(u_shift(build_ssh_pbc(L, tv, t2, th), VdL, Om, 0.25, nstL), TL),
            VdL, Om, 0.25))
        gT0 = berry_phase(lambda th: logu(
            u_shift(build_ssh_pbc(L, tv, t2, th), VdL, Om, 0.0, nstL), TL))

        def rl(g):
            """归约成 topo / triv / ？"""
            a = abs(g)
            if abs(a - np.pi) < 0.1 * np.pi:
                return "topo"
            if a < 0.1 * np.pi:
                return "triv"
            return f"({g/np.pi:+.3f}pi)"

        say(f"  {tv:7.3f} {rl(g0):>12s} {rl(gj):>12s} {rl(gT4):>14s} {rl(gT0):>13s}")
        for k_, v_ in (("H0", g0), ("Heff", gj), ("T4", gT4), ("T0", gT0)):
            gp[k_].append(v_)

    say("")
    say("  逐列判定（偏移量 = 到最近 0/pi 的距离，单位为 pi；排除跳变点附近一格）")

    def analyze(g, name):
        g = np.asarray(g) / np.pi
        dev = np.minimum(np.abs(g), np.abs(np.abs(g) - 1.0))       # 到 {0,1} 的距离
        lab = np.where(np.abs(g) > 0.5, 1, 0)                       # 1=topo, 0=triv
        flips = np.where(np.diff(lab) != 0)[0]
        tstar = "—"
        if len(flips):
            i = flips[0]
            tstar = f"{0.5*(t1s[i]+t1s[i+1]):.4f}  (区间 [{t1s[i]:.3f},{t1s[i+1]:.3f}])"
            keep = np.ones(len(g), bool)
            keep[max(0, i - 0):i + 2] = False                        # 排除跳变两侧
            dev_n = dev[keep]
        else:
            dev_n = dev
        say(f"    {name:>13s}  量子化偏差(排除跳变点) = {np.max(dev_n):.3e} pi"
            f"   跳变 t1* = {tstar}")
        return float(np.max(dev_n)), tstar

    d_h0, _ = analyze(gp["H0"], "H_0(静态)")
    d_eff, ts_eff = analyze(gp["Heff"], "H_eff(J_0)")
    d_t4, ts_t4 = analyze(gp["T4"], "H_F^rot(T/4)")
    d_t0, _ = analyze(gp["T0"], "H_F^rot(0)")
    say("")
    say(f"  预期边界（H_eff 的 J0 预言）= {t2*j0:.4f}")
    check(d_t4 < 1e-6, f"C: H_F^rot(T/4) 未量子化（偏差 {d_t4:.2e} pi）")
    check(d_eff < 1e-6, f"C: H_eff(J_0) 未量子化（偏差 {d_eff:.2e} pi）")
    # H_F^rot(T/4) 与 H_eff(J_0) 必须给出**逐点相同**的标签
    same = all(abs(a - b) < 1e-6 or abs(abs(a) - abs(b)) < 1e-6
               for a, b in zip(gp["T4"], gp["Heff"]))
    say(f"  ★ H_F^rot(T/4) 与 H_eff(J_0) 逐点同标签？ {same}"
        f"   （=> H_F^rot(T/4) 就是 J0 键重整化，§3.3.8 C）")
    check(same, "C: H_F^rot(T/4) 与 H_eff(J_0) 标签不同 —— 与 §3.3.8 C 矛盾")
    say(f"  ★ H_F^rot(0)（**非手征**）量子化偏差 = {d_t0:.3e} pi"
        f"  => {'量子化了，需重查' if d_t0 < 1e-6 else '不量子化 ✓ 非手征 => Z2 无保护（§3.3.8 E 的陷阱被证实）'}")
    check(d_t0 > 1e-4, "C: H_F^rot(0) 竟然量子化了 —— 与原点的非手征性矛盾")
    say("")
    say("  => 本节结论（v22 修正后**计入判据**）：")
    say("     ① H_F^rot(T/4) 量子化、跳变落在 J0 预言；② 它与 H_eff(J0) 逐点同标签；")
    say("     ③ H_F^rot(0)（非手征）不量子化 —— '把静态 H_F 塞进通量环'的陷阱被证实。")
    say("     本结果**独立确认**了 §3.3.6 的 t0 = T/4 定案。")

    say("\n" + "=" * 94)
    say(f"总结：{'全部命题成立' if not FAILS else '*** %d 项不成立 ***' % len(FAILS)}")
    for f in FAILS:
        say("   - " + f)
    say("=" * 94)
    return 0 if not FAILS else 1


def _eig(H):
    _, v = np.linalg.eigh(H)
    return v


if __name__ == "__main__":
    code = main()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "floquet_HFtau_log.txt"),
              "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    sys.exit(code)
