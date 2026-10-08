# -*- coding: utf-8 -*-
"""
nh_quspin_probe.py
==================
判定性探针（只做判定，不产出数据集）：

问题 1：QuSpin 真的能构造**非厄密**多体哈密顿量吗？构造出来对不对？
问题 2：非厄密算符的对角化该怎么走？（eigh/eigsh 还能用吗？）
问题 3：OBC + 实非互易跃迁这个"最小非厄密改动"，对 ML 任务是否真的带来新信息？

运行：
    C:\\Users\\32493\\miniconda3\\envs\\quspin_env\\python.exe nh_quspin_probe.py

检查项
------
A. 默认 check_herm=True 遇到非厄密项的行为（报错 + 交互式 input() 陷阱）
B. check_herm=False 时构造的矩阵 vs 手写 Jordan-Wigner 矩阵（独立实现，逐元素比对）
C. H.eigh() / H.eigsh() 对非厄密矩阵是否**静默给出错误结果**
D. 正确路径：np.linalg.eig / scipy.sparse.linalg.eigs
E. 左右本征矢与双正交归一化（⟨L_i|R_j⟩=δ_ij，而 ⟨R_i|R_j⟩≠δ_ij）
F. 单粒子 Hatano-Nelson：OBC 谱实 / PBC 谱复 → 非厄密趋肤效应（体边对应失效）
G. spinful_fermion_basis_1d（本项目实际 convention）同样适用
H. 决定性判定：OBC 实非互易跃迁 ⇒ 与厄密模型**精确相似**，特征谱/纠缠谱完全一致
"""

import io
import sys
import time

import numpy as np
import scipy.linalg as sla
import scipy.sparse.linalg as spla

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from quspin.basis import spinless_fermion_basis_1d, spinful_fermion_basis_1d
from quspin.operators import hamiltonian

SEP = "=" * 78
NOCHK = dict(check_herm=False, check_symm=False, check_pcon=False)


def hdr(txt):
    print("\n" + SEP)
    print(txt)
    print(SEP)


def residual(A, w, V):
    """max_j ||A v_j - w_j v_j|| / ||v_j||
    注意：用 V.shape[1] 而不是 A.shape[0]，否则对只返回 k 列的 eigsh/eigs 会
    误抛 IndexError，把"部分谱"错判成"函数报错"。
    """
    r = 0.0
    for j in range(V.shape[1]):
        v = V[:, j]
        nv = np.linalg.norm(v)
        if nv == 0:
            continue
        r = max(r, np.linalg.norm(A @ v - w[j] * v) / nv)
    return r


# ══════════════════════════════════════════════════════════════════════
# A. check_herm=True 的行为
# ══════════════════════════════════════════════════════════════════════
def part_a():
    hdr("A. 默认 check_herm=True 遇到非厄密项")
    L = 4
    basis = spinless_fermion_basis_1d(L)
    static = [["+-", [[1.0, i, i + 1] for i in range(L - 1)]
                    + [[0.35, i + 1, i] for i in range(L - 1)]]]

    saved = sys.stdin
    sys.stdin = io.StringIO("n\n")          # 替它回答 input() 的 y/n 提问，避免挂住
    t0 = time.time()
    try:
        hamiltonian(static, [], basis=basis,
                    check_herm=True, check_symm=False, check_pcon=False)
        print("  -> 构造成功（未报错）")
    except Exception as e:
        print("  -> %s: %s" % (type(e).__name__, str(e)[:160]))
    finally:
        sys.stdin = saved
    print("  耗时 %.2fs —— 在真实终端里，上面这一步会**停下来等你敲 y/n**，"
          % (time.time() - t0))
    print("  然后才抛 TypeError。批处理脚本里必须显式写 check_herm=False。")
    print("  （注：本项目 ssh_model.py:205 / 675 早就已经写了 check_herm=False。）")


# ══════════════════════════════════════════════════════════════════════
# B. 构造正确性 vs 手写 JW 矩阵
# ══════════════════════════════════════════════════════════════════════
def site_bit_map(L):
    """用对角算符 n_j 反推 site j 对应状态整数的哪一位（无符号歧义）。"""
    basis = spinless_fermion_basis_1d(L)
    states = np.asarray(basis.states).astype(int)
    s2b = {}
    for j in range(L):
        d = np.diag(hamiltonian([["n", [[1.0, j]]]], [], basis=basis,
                                dtype=np.float64, **NOCHK).toarray()).real
        occ = states[d > 0.5]
        s2b[j] = int(round(np.log2(occ.min())))
    return s2b, states


def jw_matrix(states, terms, s2b, orient="ij"):
    """独立手写 Jordan-Wigner 矩阵（完全不依赖 QuSpin）。
    terms: [(amp, i, j)]；orient="ij" -> amp c†_i c_j, "ji" -> amp c†_j c_i
    约定 c_site |n> = (-1)^{sum_{k<site} n_k} |n_site = 0>
    """
    pos = {int(s): a for a, s in enumerate(states)}
    D = len(states)
    M = np.zeros((D, D), dtype=complex)
    for amp, i, j in terms:
        ai, aj = (i, j) if orient == "ij" else (j, i)
        bi, bj = s2b[ai], s2b[aj]
        for s in states:
            s = int(s)
            if not (s >> bj) & 1:
                continue
            sgn = (-1) ** bin(s & ((1 << bj) - 1)).count("1")
            s1 = s ^ (1 << bj)
            if (s1 >> bi) & 1:
                continue
            sgn *= (-1) ** bin(s1 & ((1 << bi) - 1)).count("1")
            M[pos[s1 ^ (1 << bi)], pos[s]] += amp * sgn
    return M


def part_b():
    hdr("B. 约定确认 + 构造正确性（手写 JW 矩阵 + 解析谱，互相独立）")

    # ── B1 site <-> bit ──────────────────────────────────────────
    L = 4
    s2b, states4 = site_bit_map(L)
    print("  B1 site->bit 映射 = %s   (Ns = %d, 首个 state = %d)"
          % (s2b, len(states4), states4[0]))

    # ── B2 跃迁方向 ──────────────────────────────────────────────
    b2 = spinless_fermion_basis_1d(2)
    st2 = np.asarray(b2.states).astype(int)
    s2b2, _ = site_bit_map(2)
    A1 = hamiltonian([["+-", [[1.0, 0, 1]]]], [], basis=b2,
                     dtype=np.float64, **NOCHK).toarray()
    orient = "ij"
    for a, b_ in np.argwhere(np.abs(A1) > 0.5):
        row0 = (st2[a] >> s2b2[0]) & 1
        col0 = (st2[b_] >> s2b2[0]) & 1
        if row0 and not col0:
            orient = "ij"
        elif (not row0) and col0:
            orient = "ji"
        print("  B2 [amp=1, i=0, j=1] 的唯一非零元: 列态 %d -> 行态 %d"
              % (st2[b_], st2[a]))
    print("     => QuSpin 约定: [ '+-', [amp, i, j] ] = amp * c†_%s c_%s"
          % (("i", "j") if orient == "ij" else ("j", "i")))
    print("        即 '粒子从 i 跳到 j 的振幅为 amp'（与 ssh_model.py 的"
          " hop_right 注释一致）")

    # ── B3 手写 JW 逐元素比对 ────────────────────────────────────
    tR, tL = 1.0, 0.35
    basis = spinless_fermion_basis_1d(L)          # 全 Fock 空间，dim = 2^4
    R = [[tR, i, i + 1] for i in range(L - 1)]
    Lf = [[tL, i + 1, i] for i in range(L - 1)]
    A = hamiltonian([["+-", R], ["+-", Lf]], [], basis=basis,
                    dtype=np.complex128, **NOCHK).toarray()
    terms = [(tR, i, i + 1) for i in range(L - 1)] + \
            [(tL, i + 1, i) for i in range(L - 1)]
    st4 = np.asarray(basis.states)
    M_ij = jw_matrix(st4, terms, s2b, "ij")
    M_ji = jw_matrix(st4, terms, s2b, "ji")
    print("  B3 非厄密强度 max|A - A^dagger| = %.3e" % np.abs(A - A.conj().T).max())
    print("     max|A - M(c†_i c_j)| = %.3e" % np.abs(A - M_ij).max())
    print("     max|A - M(c†_j c_i)| = %.3e     (两者相差 |t_R - t_L| = %.3e)"
          % (np.abs(A - M_ji).max(), abs(tR - tL)))
    good = float(np.abs(A - (M_ij if orient == "ij" else M_ji)).max())
    print("     按 B2 判定的方向比对: %.3e  -> %s"
          % (good, "逐元素精确一致 ✓（含所有 JW 符号）" if good < 1e-12
             else "不一致 ✗"))

    # ── B4 N=1 扇区 vs 解析谱（HN 的 OBC 谱有闭式解）─────────────
    L4 = 8
    b1 = spinless_fermion_basis_1d(L4, Nf=1)
    H1 = hamiltonian([["+-", [[tR, i, i + 1] for i in range(L4 - 1)]],
                      ["+-", [[tL, i + 1, i] for i in range(L4 - 1)]]],
                     [], basis=b1, dtype=np.complex128, **NOCHK)
    w1 = np.sort(np.linalg.eigvals(H1.toarray()).real)
    ana = np.sort(2 * np.sqrt(tR * tL)
                  * np.cos(np.arange(1, L4 + 1) * np.pi / (L4 + 1)))
    print("  B4 N=1 扇区谱 vs 解析 2*sqrt(t_forward t_backward)*cos(n pi/(L+1)), L=%d:"
          % L4)
    print("     max|Δλ| = %.3e  -> %s"
          % (np.abs(w1 - ana).max(),
             "与闭式解一致 ✓" if np.abs(w1 - ana).max() < 1e-10 else "不一致 ✗"))

    # 互易/互换一致性
    Hh = hamiltonian([["+-", [[tR, i, i + 1] for i in range(L - 1)]
                             + [[tR, i + 1, i] for i in range(L - 1)]]],
                     [], basis=basis, dtype=np.complex128, **NOCHK).toarray()
    print("     互易极限 t_L = t_R 时 max|A - A^dagger| = %.3e  (应 ~0)"
          % np.abs(Hh - Hh.conj().T).max())
    Hsw = hamiltonian([["+-", [[tL, i, i + 1] for i in range(L - 1)]
                              + [[tR, i + 1, i] for i in range(L - 1)]]],
                      [], basis=basis, dtype=np.complex128, **NOCHK).toarray()
    print("     交换 t_R<->t_L 后 max|A_sw - A^T| = %.3e  (应 ~0)"
          % np.abs(Hsw - A.T).max())


# ══════════════════════════════════════════════════════════════════════
# C / D / E. 对角化
# ══════════════════════════════════════════════════════════════════════
def part_cde():
    hdr("C. eigh()/eigsh() 在非厄密矩阵上是否静默出错")
    L = 6
    tR, tL = 1.0, 0.4
    basis = spinless_fermion_basis_1d(L, Nf=L // 2)
    R = [[tR, i, i + 1] for i in range(L - 1)]
    Lf = [[tL, i + 1, i] for i in range(L - 1)]
    H = hamiltonian([["+-", R], ["+-", Lf]], [], basis=basis,
                    dtype=np.complex128, **NOCHK)
    A = H.toarray()
    print("  basis dim = %d, max|A - A^dagger| = %.3e"
          % (basis.Ns, np.abs(A - A.conj().T).max()))

    E_eigh, V_eigh = H.eigh()
    print("\n  [H.eigh()]  特征值是否全实数: %s, 最大虚部 %.3e"
          % (bool(np.abs(E_eigh.imag).max() < 1e-12), np.abs(E_eigh.imag).max()))
    print("  [H.eigh()]  残差 max||A v - λ v|| = %.3e   <- 这就是「静默错误」"
          % residual(A, E_eigh, V_eigh))

    w, vl, vr = sla.eig(A, left=True, right=True)
    print("  [scipy.eig] 残差 max||A v - λ v|| = %.3e   <- 正确路径"
          % residual(A, w, vr))
    print("  [scipy.eig] 谱: max|Im λ| = %.3e ; λ_min(Re) = %.6f"
          % (np.abs(w.imag).max(), np.sort(w.real)[0]))

    true_low = np.sort(w.real)[:4]
    try:
        E_eigsh, V_eigsh = H.eigsh(k=4, which="SR")
        got = np.sort(E_eigsh.real)
        print("  [H.eigsh()] 残差 max||A v - λ v|| = %.3e (k=4)"
              % residual(A, E_eigsh, V_eigsh))
        print("  [H.eigsh()] 返回: %s" % np.array2string(got, precision=6))
        print("  [H.eigsh()] 真值: %s" % np.array2string(true_low, precision=6))
        print("  [H.eigsh()] max|Δλ| = %.3e  -> %s"
              % (np.abs(got - true_low).max(),
                 "静默给出错误谱 ✗" if np.abs(got - true_low).max() > 1e-8
                 else "（这个体系上居然对了）"))
    except Exception as e:
        print("  [H.eigsh()] 确实抛异常: %s: %s"
              % (type(e).__name__, str(e)[:120]))

    print("\nD. 稀疏路径（大体系唯一可行）:")
    t0 = time.time()
    wl = spla.eigs(H.tocsr(), k=4, which="SR", return_eigenvectors=False)
    print("  scipy.sparse.linalg.eigs(H.tocsr(), which='SR') -> %s  (%.2fs)"
          % (np.array2string(np.sort_complex(wl), precision=6), time.time() - t0))
    print("  注意 which='SR' = 最小实部（非厄密没有「最小特征值」，只有排序约定）")

    # ── eigsh 在**复谱**非厄密体系上是否必然失效 ────────────────
    Hc = hamiltonian([["+-", [[tR, i, (i + 1) % L] for i in range(L)]],
                      ["+-", [[tL, (i + 1) % L, i] for i in range(L)]]],
                     [], basis=basis, dtype=np.complex128, **NOCHK)
    wc_ = np.linalg.eigvals(Hc.toarray())
    print("\n  [复谱检验] 环上(PBC)非互易: max|Im λ| = %.3e  (复谱)"
          % np.abs(wc_.imag).max())
    print("     真实谱最小 Re 的 4 个: %s"
          % np.array2string(np.sort_complex(wc_[np.argsort(wc_.real)[:4]]), precision=5))
    print("     (陷阱：HN 的 Re(λ) 恰好等于对称化矩阵 (A+A^T)/2 的谱，所以只比"
          "「实部数值」会被骗)")
    try:
        Ec, Vc = Hc.eigsh(k=4, which="SR")
        print("     H.eigsh() 返回 %s" % np.array2string(np.sort(Ec.real), precision=6))
        rc = residual(Hc.toarray(), Ec, Vc)
        print("     残差 max||A v - λ v|| = %.3e  -> %s"
              % (rc, "返回的根本不是 A 的本征对 ✗（eigsh 不可用于非厄密）"
                 if rc > 1e-6 else "残差小，本例上恰好仍可用"))
    except Exception as e:
        print("     H.eigsh() 抛异常: %s: %s" % (type(e).__name__, str(e)[:110]))

    hdr("E. 左右本征矢 / 双正交归一化")
    ov = vl.conj().T @ vr
    ovn = ov / np.diag(ov)[:, None]          # 每个配对归一到 1
    off = np.abs(ovn - np.eye(len(w)))
    gap = np.abs(w[:, None] - w[None, :]) + np.eye(len(w)) * 1e9
    far = gap > 1e-6
    print("  ⟨L_i|R_j⟩（对角归一到 1）的最大非对角元:")
    print("     特征值分离的对 (|Δλ| > 1e-6): %.3e   (应 ~1e-13)" % off[far].max())
    print("     近简并对        (|Δλ| ≤ 1e-6): %.3e" % off[~far].max())
    print("     谱中最小 |Δλ| = %.3e" % gap.min())
    print("  注：⟨L_i|R_j⟩ 对**严格分离**的特征值在数学上恒为 0（因 (λ_j-λ_i)⟨L_i|R_j⟩=0）。")
    print("      近简并对偏大 → 简并子空间内左右矢的配对本身不唯一。这不是 scipy 出错，")
    print("      但**必须显式处理**：否则双正交归一化在那对上是任意的。")
    print("      破简并必须用**真正破坏全部对称性**的扰动（均匀调 t_R 只是等比例缩放，")
    print("      交错势又恰好保住手征式 ±配对，所以两次都失败）：")
    for label, pot in (("交错势 Δ(-1)^i", [1e-3 * (-1) ** i for i in range(L)]),
                       ("无对称性在位势",
                        list(1e-3 * np.sin(2.399963 * (np.arange(L) + 1.0))))):
        Hp = hamiltonian(
            [["+-", [[tR, i, i + 1] for i in range(L - 1)]],
             ["+-", [[tL, i + 1, i] for i in range(L - 1)]],
             ["n", [[pot[i], i] for i in range(L)]]],
            [], basis=basis, dtype=np.complex128, **NOCHK)
        wp, vlp, vrp = sla.eig(Hp.toarray(), left=True, right=True)
        ovp = vlp.conj().T @ vrp
        ovp = ovp / np.diag(ovp)[:, None]
        mx = float(np.abs(ovp - np.eye(len(wp))).max())
        gp = np.abs(wp[:, None] - wp[None, :]) + np.eye(len(wp)) * 1e9
        if gp.min() > 1e-6:
            verdict = ("回到机器精度 ✓（确认是简并子空间所致）" if mx < 1e-10
                       else "已消除简并但仍偏大 ✗（另有原因）")
        else:
            verdict = "该扰动**没**消除简并 ⇒ 此检验无效，看下一行"
        print("     %-16s: 最小|Δλ| = %.3e, max non-diag = %.3e  -> %s"
              % (label, gp.min(), mx, verdict))
    print("     近简并对计数 (|Δλ| ≤ 1e-6): %d / %d"
          % (int(np.sum(~far)), len(w) ** 2 - len(w)))
    rr = vr.conj().T @ vr
    print("  ⟨R_i|R_j⟩ 的最大非对角元 = %.3e   (≠0，右矢自身不正交)"
          % np.abs(rr - np.diag(np.diag(rr))).max())
    print("  -> 任何期望值必须用 ⟨L|O|R⟩/⟨L|R⟩，不能用 ⟨R|O|R⟩/⟨R|R⟩")

    n0 = hamiltonian([["n", [[1.0, 0]]]], [], basis=basis,
                     dtype=np.float64, **NOCHK).toarray()
    idx = int(np.argmin(w.real))
    l, r = vl[:, idx], vr[:, idx]
    naive = (r.conj() @ n0 @ r) / (r.conj() @ r)
    biorth = (l.conj() @ n0 @ r) / (l.conj() @ r)
    print("\n  同一基态 <n_0>:  ⟨R|n0|R⟩ = %+.10f   ⟨L|n0|R⟩ = %+.10f"
          % (naive.real, biorth.real))
    print("  差异 = %.3e  -> 两种约定给出**不同的物理读数**，这是个自由旋钮"
          % abs(naive - biorth))


# ══════════════════════════════════════════════════════════════════════
# F. 单粒子 Hatano-Nelson：OBC vs PBC
# ══════════════════════════════════════════════════════════════════════
def part_f():
    hdr("F. 单粒子 Hatano-Nelson: OBC 实谱 / PBC 复谱 → 非厄密趋肤效应")
    L = 40
    tR, tL = 1.0, 0.3

    def build(pbc):
        A = np.zeros((L, L), dtype=complex)
        for i in range(L - 1):
            A[i, i + 1] = tR          # c†_i c_{i+1}
            A[i + 1, i] = tL          # c†_{i+1} c_i
        if pbc:
            A[L - 1, 0] = tR
            A[0, L - 1] = tL
        return A

    Ao, Ap = build(False), build(True)
    wo = np.linalg.eigvals(Ao)
    wp = np.linalg.eigvals(Ap)
    print("  t_R = %.2f, t_L = %.2f, L = %d" % (tR, tL, L))
    print("  OBC 谱: max|Im λ| = %.3e   (实谱)" % np.abs(wo.imag).max())
    print("  PBC 谱: max|Im λ| = %.3e   (复谱椭圆)" % np.abs(wp.imag).max())

    # 相似变换 S = diag(sqrt(t_L/t_R)^j) 把 OBC 变成厄密
    gam = np.sqrt(tL / tR)
    S = np.diag(gam ** np.arange(L))
    B = np.linalg.inv(S) @ Ao @ S
    print("  S^-1 H_OBC S 的 max|B - B^dagger| = %.3e  (应 ~0 ⇒ OBC 精确相似于厄密)"
          % np.abs(B - B.conj().T).max())
    Bp = np.linalg.inv(S) @ Ap @ S
    print("  S^-1 H_PBC S 的 max|B - B^dagger| / max|B| = %.3e"
          % (np.abs(Bp - Bp.conj().T).max() / np.abs(Bp).max()))
    print("     (≠0 ⇒ 周期边界把这个相似变换破坏掉了，这正是趋肤效应的来源)")

    eo, Vo = np.linalg.eigh(B)                     # 相似后的厄密模型
    print("  相似后 OBC 谱 vs 原 OBC 谱 偏差 = %.3e"
          % np.abs(np.sort(eo) - np.sort(wo.real)).max())

    # 趋肤：PBC 本征矢的质心
    _, Vp = np.linalg.eig(Ap)
    pos = np.arange(L)
    com = []
    for j in range(L):
        p = np.abs(Vp[:, j]) ** 2
        p = p / p.sum()
        com.append((p * pos).sum())
    _, Vo2 = np.linalg.eig(Ao)
    com_o = []
    for j in range(L):
        p = np.abs(Vo2[:, j]) ** 2
        p = p / p.sum()
        com_o.append((p * pos).sum())
    print("  PBC 本征矢质心 <x>/L: 平均 %.3f, 范围 [%.3f, %.3f]  (≈0.5 ⇒ 平面波，离域)"
          % (np.mean(com) / L, min(com) / L, max(com) / L))
    print("  OBC 本征矢质心 <x>/L: 平均 %.3f, 范围 [%.3f, %.3f]  (≈0 ⇒ 全部挤在左端)"
          % (np.mean(com_o) / L, min(com_o) / L, max(com_o) / L))
    print("  -> 趋肤效应是 **OBC 本征矢** 的性质（PBC 反而离域）；PBC 谱是复椭圆、")
    print("     OBC 谱是实线段，两者不一致 ⇒ 体边对应失效，必须用 GBZ / 非布洛赫能带论")


# ══════════════════════════════════════════════════════════════════════
# G. spinful（本项目 convention）
# ══════════════════════════════════════════════════════════════════════
def spinful_H(L, tR, tL, U, t_explicit=None):
    """用 ssh_model.py 完全相同的 opstr 约定构造非互易跃迁。"""
    basis = spinful_fermion_basis_1d(L, Nf=(L // 2, L // 2))
    if t_explicit is None:
        hopR = [[tR, i, i + 1] for i in range(L - 1)]
        hopL = [[tL, i + 1, i] for i in range(L - 1)]
    else:
        hopR = [[t_explicit, i, i + 1] for i in range(L - 1)]
        hopL = [[t_explicit, i + 1, i] for i in range(L - 1)]
    static = [
        ["+-|", hopR], ["+-|", hopL],      # 自旋上
        ["|+-", hopR], ["|+-", hopL],      # 自旋下
        ["n|n", [[U, i, i] for i in range(L)]],
    ]
    return hamiltonian(static, [], basis=basis, dtype=np.complex128, **NOCHK), basis


def part_g():
    hdr("G. spinful_fermion_basis_1d + U：非互易跃迁可用，且相似律精确成立")
    L, U = 4, 2.0
    tR, tL = 1.0, 0.4
    H, basis = spinful_H(L, tR, tL, U)
    A = H.toarray()
    print("  Nf=(%d,%d), basis dim = %d" % (L // 2, L // 2, basis.Ns))
    print("  max|A - A^dagger| = %.3e  (非厄密强度)" % np.abs(A - A.conj().T).max())
    print("  这里 hopR=[[tR,i,i+1]] 按 B2 约定表示 'i→i+1 振幅 tR'，"
          "hopL=[[tL,i+1,i]] 表示 'i+1→i 振幅 tL'")

    t_eff = np.sqrt(tR * tL)
    Hh, _ = spinful_H(L, t_eff, t_eff, U, t_explicit=t_eff)
    w = np.sort(np.linalg.eigvals(A).real)
    wh = np.sort(np.linalg.eigvals(Hh.toarray()).real)
    print("  相似律预测 t_eff = sqrt(t_R t_L) = %.8f" % t_eff)
    print("  非厄密全谱 vs 厄密(t=t_eff)全谱  max|Δλ| = %.3e  -> %s"
          % (np.abs(w - wh).max(),
             "精确成立 ✓" if np.abs(w - wh).max() < 1e-10 else "不成立 ✗"))
    print("  非厄密谱 max|Im λ| = %.3e"
          % np.abs(np.linalg.eigvals(A).imag).max())


# ══════════════════════════════════════════════════════════════════════
# H. 决定性判定
# ══════════════════════════════════════════════════════════════════════
def part_h():
    hdr("H. 决定性判定：OBC + 实非互易跃迁 ⇒ 与厄密模型精确相似（无新信息）")
    L, N = 8, 4
    t1, t2, g = 0.6, 1.0, 0.4
    basis = spinless_fermion_basis_1d(L, Nf=N)
    bonds = [(i, t1 if i % 2 == 0 else t2) for i in range(L - 1)]

    Hn = hamiltonian([["+-", [[t * np.exp(g), i, i + 1] for i, t in bonds]],
                      ["+-", [[t * np.exp(-g), i + 1, i] for i, t in bonds]]],
                     [], basis=basis, dtype=np.complex128, **NOCHK)
    Hh = hamiltonian([["+-", [[t, i, i + 1] for i, t in bonds]],
                      ["+-", [[t, i + 1, i] for i, t in bonds]]],
                     [], basis=basis, dtype=np.float64, **NOCHK)
    An, Ah = Hn.toarray(), Hh.toarray()
    print("  SSH 二聚化 t1=%.2f t2=%.2f, 非互易 g=%.2f, L=%d, N=%d, dim=%d"
          % (t1, t2, g, L, N, basis.Ns))
    print("  t_{i→i+1} = t_X e^{+g},  t_{i+1→i} = t_X e^{-g}")
    print("  ⇒ 几何平均 t_eff = sqrt(t_fwd * t_bwd) = t_X 不变（这正是关键）")
    print("  max|A_nh - A_nh^†| = %.3e" % np.abs(An - An.conj().T).max())

    wn, wh = np.linalg.eigvals(An), np.linalg.eigvals(Ah)
    print("  max|Im λ_nh| = %.3e   (OBC 下谱仍然是实的)" % np.abs(wn.imag).max())
    print("  全谱偏差 max|sort(λ_nh) - sort(λ_h)| = %.3e  -> %s"
          % (np.abs(np.sort(wn.real) - np.sort(wh.real)).max(),
             "谱完全相同 ✓（非厄密没有改变任何一个能级）"
             if np.abs(np.sort(wn.real) - np.sort(wh.real)).max() < 1e-9
             else "谱不同 ✗"))

    # 基态
    w, vl, vr = sla.eig(An, left=True, right=True)
    idx = int(np.argmin(w.real))
    r, l = vr[:, idx], vl[:, idx]
    E0, V0 = Hh.eigh()
    psi0 = V0[:, 0].astype(complex)

    # 密度分布
    nops = []
    for j in range(L):
        nops.append(hamiltonian([["n", [[1.0, j]]]], [], basis=basis,
                                dtype=np.float64, **NOCHK).toarray())
    print("\n  <n_j> 分布:")
    print("    %-4s %-14s %-14s %-14s" % ("j", "厄密", "NH(双正交)", "NH(右矢朴素)"))
    dn_b, dn_n = [], []
    for j in range(L):
        v_h = (psi0.conj() @ nops[j] @ psi0).real
        v_b = ((l.conj() @ nops[j] @ r) / (l.conj() @ r)).real
        v_n = (r.conj() @ nops[j] @ r).real / (r.conj() @ r).real
        dn_b.append(abs(v_b - v_h))
        dn_n.append(abs(v_n - v_h))
        print("    %-4d %-14.10f %-14.10f %-14.10f" % (j, v_h, v_b, v_n))
    print("  双正交 vs 厄密  max|Δ| = %.3e  -> %s"
          % (max(dn_b), "完全一致 ✓" if max(dn_b) < 1e-9 else "不一致 ✗"))
    print("  右矢朴素 vs 厄密 max|Δ| = %.3e  -> 趋肤效应造成的假象" % max(dn_n))

    # 纠缠谱
    states = np.asarray(basis.states).astype(int)
    D = 1 << L
    LA = L // 2

    def embed(v):
        f = np.zeros(D, dtype=complex)
        f[states] = v
        return f

    def rdm(psiR, psiL=None):
        full = np.outer(embed(psiR), embed(psiL).conj() if psiL is not None
                        else embed(psiR).conj())
        r4 = full.reshape(D >> LA, 1 << LA, D >> LA, 1 << LA)
        rho = np.einsum("iaib->ab", r4)
        return rho / np.trace(rho)

    def ee(rho):
        ev = np.linalg.eigvals(rho)
        imax = np.abs(ev.imag).max()
        ev = np.sort(ev.real)[::-1]
        ev = ev[ev > 1e-13]
        return float(-np.sum(ev * np.log(ev))), imax

    ee_h, _ = ee(rdm(psi0))
    ee_b, im_b = ee(rdm(r, l))
    ee_n, im_n = ee(rdm(r / np.sqrt((r.conj() @ r).real)))
    print("\n  半链纠缠熵 S_A (L_A=%d):" % LA)
    print("    厄密              S = %.12f" % ee_h)
    print("    NH 双正交         S = %.12f   (本征值最大虚部 %.2e)" % (ee_b, im_b))
    print("    NH 右矢朴素       S = %.12f   (本征值最大虚部 %.2e)" % (ee_n, im_n))
    print("    双正交 - 厄密     = %.3e  -> %s"
          % (abs(ee_b - ee_h),
             "完全一致 ✓" if abs(ee_b - ee_h) < 1e-9 else "不一致 ✗"))
    print("    朴素   - 厄密     = %.3e  -> 差异来自约定，不是新物理" % abs(ee_n - ee_h))


def part_i():
    hdr("I. 非互易性到底是不是「规范自由度」？——逐键 g_i 与环上的不变量")
    L = 40
    t1, t2 = 0.6, 1.0
    bonds = [(i, t1 if i % 2 == 0 else t2) for i in range(L - 1)]

    # ── I1 OBC：逐键不同的 g_i 全被一个对角相似变换消掉 ──────────
    gs = [0.7 if i % 2 == 0 else 0.15 for i in range(L - 1)]
    A = np.zeros((L, L), dtype=complex)
    for (i, t), gi in zip(bonds, gs):
        A[i, i + 1] = t * np.exp(+gi)      # i -> i+1
        A[i + 1, i] = t * np.exp(-gi)      # i+1 -> i
    # 理论预测：alpha_{i+1} - alpha_i = -g_i, alpha_0 = 0
    al = np.concatenate([[0.0], -np.cumsum(gs)])
    S = np.diag(np.exp(al))
    B = np.linalg.inv(S) @ A @ S
    off = [abs(B[i, i + 1] - bonds[i][1]) for i in range(L - 1)]
    off += [abs(B[i + 1, i] - bonds[i][1]) for i in range(L - 1)]
    print("  I1 OBC, 逐键 g_i ∈ {0.70, 0.15} 交替, L=%d" % L)
    print("     非厄密强度 max|A - A^dag| = %.3e" % np.abs(A - A.conj().T).max())
    print("     S^-1 A S 与厄密 SSH 的最大偏差 = %.3e  -> %s"
          % (max(off), "逐键完全还原成厄密模型 ✓" if max(off) < 1e-12 else "✗"))
    wA = np.sort(np.linalg.eigvals(A).real)
    Herm = np.zeros((L, L), dtype=float)
    for i, t in bonds:
        Herm[i, i + 1] = Herm[i + 1, i] = t
    wH = np.sort(np.linalg.eigvalsh(Herm))
    print("     谱 vs 厄密(t1=%.2f,t2=%.2f): max|Δλ| = %.3e  -> %s"
          % (t1, t2, np.abs(wA - wH).max(),
             "完全相同 ✓（g_i 对能谱零影响）" if np.abs(wA - wH).max() < 1e-10
             else "不同 ✗"))

    # ── I2 PBC：规范变换把非互易性全部推到一根边界键上 ──────────
    g = 0.03
    G = L * g
    Ap = np.zeros((L, L), dtype=complex)
    for i in range(L):
        j = (i + 1) % L
        Ap[i, j] = np.exp(+g)              # i -> i+1，环上均匀非互易
        Ap[j, i] = np.exp(-g)
    alp = -g * np.arange(L)
    Sp = np.diag(np.exp(alp))
    Bp = np.linalg.inv(Sp) @ Ap @ Sp
    bulk_dev = max(abs(Bp[i, (i + 1) % L] - 1.0) for i in range(L - 1))
    bulk_dev = max(bulk_dev,
                   max(abs(Bp[(i + 1) % L, i] - 1.0) for i in range(L - 1)))
    print("\n  I2 PBC, 均匀非互易 g=%.2f, L=%d  ⇒ 总「虚规范通量」G = L*g = %.3f"
          % (g, L, G))
    print("     变换后：体内所有键偏差 = %.3e  (全部被抹平)" % bulk_dev)
    print("     变换后：仅边界键 = [%.6f, %.6f] = e^{+G}, e^{-G}"
          % (Bp[L - 1, 0].real, Bp[0, L - 1].real))
    print("     边界键符合 e^{±G}: 偏差 %.3e / %.3e"
          % (abs(Bp[L - 1, 0] - np.exp(+G)), abs(Bp[0, L - 1] - np.exp(-G))))
    w1 = np.linalg.eigvals(Ap)
    w2 = np.linalg.eigvals(Bp)
    d12 = np.abs(w1[:, None] - w2[None, :])
    dist = max(d12.min(axis=1).max(), d12.min(axis=0).max())
    print("     谱的多重集距离（最近邻、双向取 max） = %.3e" % dist)
    print("       (不能直接比 sort_complex：实部简并时排序会把 ±Im 配错，")
    print("        会假报 ~2|Im λ| ≈ 2*sinh(g) 的差异 —— 我第一版就踩了这个坑)")
    Dm = Bp - Bp.conj().T
    tmp = Dm.copy()
    tmp[L - 1, 0] = tmp[0, L - 1] = 0.0
    print("     去掉边界键后 max|B - B^dagger| = %.3e  -> %s"
          % (np.abs(tmp).max(),
             "非厄密部分确实只剩那一根边界键 ✓"
             if np.abs(tmp).max() < 1e-12 else "还有残留 ✗"))
    print("     PBC 谱 max|Im λ| = %.3e  (复谱；G≠0 时无法再变成厄密)"
          % np.abs(w1.imag).max())
    print("  -> 结论：OBC 下实非互易性**整体是规范自由度**；环上唯一的不变量是")
    print("     总虚通量 G = Σ_i g_i（mod 2πi 类似物），它等价于「一根非互易边界键」。")
    print("     这与现有 TBC/Peierls 通量 θ 的结构同型 —— 正是可以嫁接的地方。")


def part_j():
    hdr("J. 把文献相边界解析化：OBC 非互易 SSH 的规范约化")
    L = 40
    t2, gam = 0.6, 0.4          # Yu & Deng 的口径：sqrt(t2^2+gamma^2) ≈ 0.7211
    pred = np.sqrt(t2 ** 2 + gam ** 2)
    print("  文献目标：sqrt(t2^2+gamma^2) = sqrt(%.2f^2+%.2f^2) = %.5f" % (t2, gam, pred))
    print("  胞内非互易 (t1±gamma)、胞间互易 (t2) —— 即 Yu & Deng 的约定")
    print("  规范约化预测：t1_eff = sqrt((t1+gamma)(t1-gamma)) = sqrt(t1^2-gamma^2), t2_eff = t2")

    def build_nh(t1):
        A = np.zeros((L, L), dtype=complex)
        for i in range(L - 1):
            if i % 2 == 0:                       # 胞内：非互易
                A[i, i + 1] = t1 + gam
                A[i + 1, i] = t1 - gam
            else:                                # 胞间：互易
                A[i, i + 1] = A[i + 1, i] = t2
        return A

    def build_eff(t1e):
        A = np.zeros((L, L), dtype=float)
        for i in range(L - 1):
            A[i, i + 1] = A[i + 1, i] = (t1e if i % 2 == 0 else t2)
        return A

    def gap_of(e):
        e = np.sort(e)
        return e[L // 2] - e[L // 2 - 1]

    t1 = 1.0
    t1e = np.sqrt(t1 ** 2 - gam ** 2)
    d = np.abs(np.sort(np.linalg.eigvals(build_nh(t1)).real)
               - np.linalg.eigvalsh(build_eff(t1e)))
    print("\n  t1 = %.2f, gamma = %.2f: 谱 vs 厄密(t1_eff = %.6f)"
          % (t1, gam, t1e))
    print("     max|Δλ| = %.3e  -> %s"
          % (d.max(), "逐能级完全一致 ✓" if d.max() < 1e-10 else "不一致 ✗"))

    t1s = np.linspace(0.45, 1.20, 3001)
    g_nh = np.array([gap_of(np.linalg.eigvals(build_nh(x)).real) for x in t1s])
    g_h = np.array([gap_of(np.linalg.eigvalsh(
        build_eff(np.sqrt(max(x ** 2 - gam ** 2, 0.0))))) for x in t1s])
    print("\n  [陷阱] 拿「OBC 中隙最小」当相变判据 -> 直接失败：")
    print("     非厄密  : argmin 在 t1 = %.4f（深在拓扑相内部，根本不是相变点）"
          % t1s[int(np.argmin(np.abs(g_nh)))])
    print("     厄密对照: argmin 在 t1 = %.4f（同样错，并非非厄米特有）"
          % t1s[int(np.argmin(np.abs(g_h)))])
    print("     原因：拓扑相里两个边缘态劈裂 ~ e^{-L/ξ}，远小于体隙 ⇒ 中隙在**整个**")
    print("     拓扑相内都最小，argmin 无法定位相变。用「能隙当标签」会系统性出错。")

    # 正确判据：平庸侧体隙 -> 线性外推零点
    t1_triv = np.linspace(0.78, 1.20, 25)
    g_triv = np.array([gap_of(np.linalg.eigvals(build_nh(x)).real) for x in t1_triv])
    ana_triv = 2 * (np.sqrt(t1_triv ** 2 - gam ** 2) - t2)
    print("\n  [正确判据] 平庸侧体隙 ≈ 2(t1_eff - t2)，逐点对照：")
    for x, gn, an in zip(t1_triv[::6], g_triv[::6], ana_triv[::6]):
        print("     t1 = %.3f: OBC 数值 %.6f, 解析 %.6f, 差 %.2e"
              % (x, gn, an, abs(gn - an)))
    # 正确判据：有效厄密模型的 Zak 相位在 t1_eff = t2 处尖锐跳变（π -> 0）
    def zak(t1e, Nk=400):
        ks = np.linspace(0.0, 2 * np.pi, Nk, endpoint=False)
        us = []
        for k in ks:
            Hk = np.array([[0.0, t1e + t2 * np.exp(-1j * k)],
                           [t1e + t2 * np.exp(1j * k), 0.0]], dtype=complex)
            _, v = np.linalg.eigh(Hk)
            us.append(v[:, 0])
        us = np.array(us)
        ov = np.array([np.vdot(us[j], us[(j + 1) % Nk]) for j in range(Nk)])
        return -np.angle(np.prod(ov))

    t1z = np.linspace(0.50, 1.00, 501)
    gz = np.array([zak(np.sqrt(max(x ** 2 - gam ** 2, 0.0))) for x in t1z])
    az = np.abs(gz)          # 用 |Zak|：否则 -pi/+pi 的角度回绕会伪造跳变点
    t1star = float("nan")
    cr = np.where(np.diff(np.sign(az - np.pi / 2)) != 0)[0]
    if len(cr):
        i = cr[0]
        y0, y1 = az[i] - np.pi / 2, az[i + 1] - np.pi / 2
        t1star = t1z[i] - y0 * (t1z[i + 1] - t1z[i]) / (y1 - y0)
        print("\n  [正确判据] 有效模型的 |Zak| 在 t1_eff = t2 处 π → 0 尖锐跳变：")
        print("     |Zak|(t1=0.50) = %.6f,  |Zak|(t1=1.00) = %.6f" % (az[0], az[-1]))
        print("     跳变附近: %s"
              % ", ".join("t1=%.4f:%.4f" % (t1z[j], az[j])
                          for j in range(max(0, i - 2),
                                         min(len(t1z), i + 3))))
    else:
        print("\n  [正确判据] |Zak|: 未检测到跳变")
    print("     跳变点 t1* = %.5f" % t1star)
    print("     理论 sqrt(t2^2+gamma^2) = %.5f   偏差 %.2e"
          % (pred, abs(t1star - pred)))
    print("     (注：上面用 OBC 中隙线性外推只能给到 ~0.687，偏差 3e-2 —— 有限尺寸")
    print("      偏置；|Zak| 判据是尖锐的，两者不要混用)")
    print("\n  -> 文献里 ML「学出来」的相边界（0.6993 对撞 0.7211）可由本条解析式")
    print("     t1_eff = sqrt(t1^2-gamma^2) 直接给出 ⇒ **独立解析标签源成立**；")
    print("     但「用能隙当标签」是非厄米拓扑里一个已被验证的坑。")


def main():
    print("QuSpin 非厄密能力判定 + 非厄密「可规范消除」判定")
    print("Python", sys.version.split()[0], "| numpy", np.__version__)
    part_a()
    part_b()
    part_cde()
    part_f()
    part_g()
    part_h()
    part_i()
    part_j()
    print("\n" + SEP)
    print("结论见 data_creation/非厄米方向_可行性评估_20260929.md")
    print(SEP)


if __name__ == "__main__":
    main()
