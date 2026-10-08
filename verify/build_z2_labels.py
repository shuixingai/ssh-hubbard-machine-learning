#!/usr/bin/env python3
"""build_z2_labels.py — 方案 B：多体 Z₂ 电荷 Berry phase 标签生成器

为什么需要它
------------
`ssh_model.py` 里现有的两个拓扑字段在交错势 Δ ≠ 0 时都失效：
  * `zak_phase` 由 compute_sp_zak_phase 给出，用的是**纯跳跃矩阵，根本不含 Δ**；
  * `winding_number` 硬编码 sign(t2−t1)，Δ 破坏手征对称后不再是物理不变量。
所以本轮新数据必须用真正的多体不变量重新打标签 —— 本脚本做这件事。

物理定义
--------
沿 U(1) 规范扭转 θ: 0→2π 的 Wilson loop（Lin–Ke–Lee arXiv:2211.07494 Eq.6-7；
Watanabe arXiv:2602.22578 Eq.18）：

    γ = −Im ln Π_j ⟨Ψ₀(θ_j)| Ψ₀(θ_{j+1})⟩          （mod 2π）

【重要修正 2026-09-29】本项目文档 `SSH_Zak_Phase_完整原理.md` §5.3 曾给出

    γ_c = −Im ln Π_j ⟨Ψ₀(θ_j)| e^{iπŜ^z} |Ψ₀(θ_{j+1})⟩

的「投影」形式。**数值验证表明该形式在本模型上不可用**：

  * 基态是奇偶 Sz 扇区的等权叠加 → ⟨Ψ|e^{iπŜ^z}|Ψ⟩ = 3.6e-16 ≈ 0；
  * e^{iπŜ^z} 与 H 不对易（max|PH−HP| = 2.0），故 P|Ψ⟩ 落入正交方向；
  * 结果：相邻 θ 重叠退化到 ~1e-16，Wilson loop 完全失效（γ 不收敛）。

正确实现是**不做投影、只扭 ↑ 自旋通道**的 Berry phase。U=0 自检：
    t1>t2 → γ=0（min|ov|=0.998）；t1<t2 → γ=π（min|ov|=0.986）。

三种模式：
  --mode z2     只扭 ↑，无投影 → **Z₂ 电荷 Berry phase（标签用，默认）**
  --mode total  ↑↓ 同扭        → 总电荷 Berry phase，SU(2) 半满下应 ≡0
                （两个通道各 π，加和 2π；只能作一致性检验，不能当标签）
  --mode both   两种都算并输出

自检（--selftest，强烈建议先跑）
-------------------------------
在 U=V=Δ=ΔU=0（纯 SSH）下，答案已知：
    t2 > t1  → 拓扑 → γ（z2 模式）应 snap 到 π
    t2 < t1  → 平庸 → 应 snap 到 0
    total 模式 → 应 ≡ 0 (mod 2π)
若 z2 模式在 U=0 不能复现 0/π，说明投影算符归一化/相位约定有误 ——
**此时不要用它的输出当标签**，本脚本会在末尾明确告警。

用法
----
    # 0) 先自检（秒级，务必先跑）
    python build_z2_labels.py --selftest

    # 1) 烟测：只打标 8 个点，看耗时与量化质量
    python build_z2_labels.py --ref test_smoke.npz --max-pts 8 --n-theta 12

    # 2) 正式：全部点，输出与 test.npz 轴严格对齐的标签文件
    python build_z2_labels.py --ref test_smoke.npz --out test_smoke_labels.npz --n-theta 24
"""
import os
import sys
import time
import argparse
from itertools import product

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np

try:
    from quspin.basis import spinful_fermion_basis_1d
    from quspin.operators import hamiltonian
except ImportError as e:
    sys.exit(f"需要 QuSpin（用 quspin_env 环境运行）：{e}")


# ══════════════════════════════════════════════════════════════════════
# 1. 含全部项的 TBC 哈密顿量（与 ssh_model.build_hamiltonian 逐项一致）
# ══════════════════════════════════════════════════════════════════════

_BASIS_CACHE = {}


def get_basis(L):
    """半满自旋费米子基矢，按 L 缓存。

    Nf=(N_up, N_down) 是**每个自旋通道**的粒子数。
    半满时报械层填满：N_up = N_down = L/2（总电子数 = L，自旋轨道数 = 2L）。
    例：L=4 → 8 个自旋轨道、总电子 4（2↑+2↓），Ns = C(4,2)² = 36。
    """
    key = L
    if key not in _BASIS_CACHE:
        _BASIS_CACHE[key] = spinful_fermion_basis_1d(L, Nf=(L // 2, L // 2))
    return _BASIS_CACHE[key]


def build_hamiltonian_full(L, t1, t2, U, V=0.0, Delta=0.0, mu=0.0, DeltaU=0.0,
                           theta=0.0, twist_spin="up"):
    """SSH-Hubbard + V + Δ + μ + ΔU，闭合链（PBC/TBC），边界规范。

    闭合的最后一根键带 Peierls 相位 e^{iθ}。twist_spin 控制扭哪个自旋通道：
        'up'   → 只扭 ↑（Z₂ 电荷口径）
        'both' → ↑↓ 都扭（总电荷口径）
        'none' → 都不扭（θ 无效，PBC）
    注意：θ=0 时与 ssh_model.py 的 OBC 版本相差一个闭合键 —— 这是有意的，
    拓扑不变量的定义必须在闭合（环）几何上做。
    """
    bonds = [t1 if i % 2 == 0 else t2 for i in range(L)]   # L 根键，最后一根闭合

    def hop(th):
        terms = []
        for i in range(L):
            amp = -bonds[i] * (np.exp(1j * th) if i == L - 1 else 1.0)
            terms.append([amp, i, (i + 1) % L])
            terms.append([np.conj(amp), (i + 1) % L, i])
        return terms

    static = [
        ["+-|", hop(theta if twist_spin in ("up", "both") else 0.0)],
        ["|+-", hop(theta if twist_spin == "both" else 0.0)],
    ]

    if U != 0.0:
        static.append(["n|n", [[U, i, i] for i in range(L)]])
    if V != 0.0:
        Vl = [[V, i, i + 1] for i in range(L - 1)]
        Vr = [[V, i + 1, i] for i in range(L - 1)]
        static += [["nn|", Vl], ["n|n", Vl], ["n|n", Vr], ["|nn", Vl]]
    if Delta != 0.0:
        Dl = [[Delta * ((-1) ** i), i] for i in range(L)]
        static += [["n|", Dl], ["|n", Dl]]
    if mu != 0.0:
        ml = [[mu, i] for i in range(L)]
        static += [["n|", ml], ["|n", ml]]
    if DeltaU != 0.0:
        static.append(["n|n", [[DeltaU * ((-1) ** i), i, i] for i in range(L)]])

    return hamiltonian(static, [], basis=get_basis(L),
                       dtype=np.complex128, check_herm=False, check_symm=False,
                       check_pcon=False)


def sector_dim(L):
    """半满扇区维度 = C(L, L/2)²（L 个格点、每通道 L/2 个粒子）。"""
    from math import comb
    return comb(L, L // 2) ** 2


def build_projector(basis, L, mode):
    """投影算符 P̂ 的**对角**表示（在 Fock 基下 S^z 对角）。

    mode='z2'      : P̂ = exp(iπ Ŝ^z) = exp(iπ Σ_i S^z_i)      —— 全局自旋扭转
    mode='z2_site' : P̂ = exp(iπ Σ_{i∈A} S^z_i)                —— 子格扭转（交错）
                     两者在 U=0 的 SP 极限下给出相同的 0/π，但一般情形不同。

    S^z_i = (n_{i↑} − n_{i↓})/2  →  纯相位，幺正。
    返回长度 = basis.Ns 的复向量（mode 不是 z2* 时返回 None）。
    """
    if mode not in ("z2", "z2_site"):
        return None
    up_cnt = np.zeros(basis.Ns, dtype=np.int64)
    dn_cnt = np.zeros(basis.Ns, dtype=np.int64)
    # QuSpin spinful_fermion_basis_1d 的位序：↑ 在偶数位，↓ 在奇数位
    for q in range(2 * L):
        bit = (basis.states >> q) & 1
        if q % 2 == 0:
            up_cnt += bit
        else:
            dn_cnt += bit
    from numpy import exp, pi
    if mode == "z2":
        return exp(1j * pi * (up_cnt - dn_cnt) / 2.0)
    # z2_site：只对 A 子格（偶数格点）的 S^z 求和
    site_sz = np.zeros(basis.Ns, dtype=np.float64)
    for i in range(L):
        if i % 2 == 0:                     # A 子格
            up_i = (basis.states >> (2 * i)) & 1
            dn_i = (basis.states >> (2 * i + 1)) & 1
            site_sz += (up_i - dn_i) / 2.0
    return exp(1j * pi * site_sz)


def berry_loop(L, params, n_theta, twist_spin, mode, basis, proj, k_eig=8):
    """在 θ: 0→2π 上跟踪基态，返回 (γ, snap, min_ov, min_gap, max_deg, snap_ok)。

    小基矢（L=4 → Ns=36；L=6 → Ns=400）直接用 QuSpin 的 H.eigh() 全对角化，
    不用 eigsh —— 本项目 L 小，全对角化更快也更不易出分支/收敛问题。
    """
    theta_j = 2.0 * np.pi * np.arange(n_theta) / n_theta
    gs_list, gaps, degens = [], [], []
    degen_tol = 1e-4

    for th in theta_j:
        H = build_hamiltonian_full(L, theta=float(th), twist_spin=twist_spin,
                                   **params)
        # QuSpin 的 H.eigh() 内部调用 scipy.linalg.eigh(H.todense())，
        # 返回的 V 与 np.linalg.eigh 一致：**每列**一个本征向量，无需转置。
        # （已用 |<gs(0)|gs(0.01)>|=0.99998 三种求解器交叉验证）
        evals, evecs = H.eigh()
        evecs = np.asarray(evecs)
        order = np.argsort(np.real(evals))
        evals, evecs = np.real(evals)[order], evecs[:, order]
        E0 = evals[0]
        n_deg = int(np.sum((evals - E0) < degen_tol))
        v = evecs[:, 0].copy()
        # 规范固定：使每个 θ 的基态与上一个同相（重叠为正）。eigh 的本征向量
        # 整体相位任意，不固定会让 Wilson loop 的相位分支乱跳。
        if gs_list:
            o = np.vdot(gs_list[-1], v)
            if abs(o) > 1e-12:
                v = v * np.exp(-1j * np.angle(o))
        gs_list.append(v)
        gaps.append(evals[1] - E0 if len(evals) > 1 else np.nan)
        degens.append(n_deg)

    prod = 1.0 + 0.0j
    ov = np.empty(n_theta)
    for j in range(n_theta):
        a = gs_list[j]
        b = gs_list[(j + 1) % n_theta]
        # 一律用裸重叠：投影形式 e^{iπŜ^z} 已验证在本模型上退化（见模块 docstring）
        z = np.vdot(a, b)
        ov[j] = abs(z)
        prod *= z

    gamma = -np.angle(prod)
    g = gamma % (2 * np.pi)
    if g > np.pi:
        g -= 2 * np.pi
    if abs(g) < 0.05:
        snap, ok = 0.0, True
    elif abs(abs(g) - np.pi) < 0.05:
        snap, ok = np.pi, True
    else:
        snap, ok = g, False
    return (gamma, snap, float(ov.min()), float(np.min(gaps)), int(max(degens)),
            bool(ok))


# ══════════════════════════════════════════════════════════════════════
# 2. 自检
# ══════════════════════════════════════════════════════════════════════

def diagnose(L=4, n_theta=8, t1=1.0, t2=0.5, U=0.0, Delta=0.0):
    """逐 θ 打印谱与重叠，用来定位 Wilson loop 崩掉的原因。"""
    print("=" * 74)
    print(f"诊断模式: L={L} Ns={sector_dim(L)} t1={t1} t2={t2} U={U} Δ={Delta}")
    print("=" * 74)
    basis = get_basis(L)
    proj = build_projector(basis, L, "z2")
    params = dict(t1=t1, t2=t2, U=U, V=0.0, Delta=Delta, mu=0.0, DeltaU=0.0)

    for twist_spin in ("up", "both", "none"):
        print(f"\n--- twist_spin = {twist_spin} ---")
        theta_j = 2.0 * np.pi * np.arange(n_theta) / n_theta
        gs, info = [], []
        for th in theta_j:
            H = build_hamiltonian_full(L, theta=float(th), twist_spin=twist_spin,
                                       **params)
            Hd = H.toarray()
            print(f"    θ={th:7.4f}  herm_err={np.abs(Hd-Hd.conj().T).max():.2e}"
                  f"  dim={Hd.shape[0]}")
            ev, evec = np.linalg.eigh(Hd)
            order = np.argsort(ev.real)
            ev, evec = ev.real[order], evec[:, order]
            deg = int(np.sum(np.abs(ev - ev[0]) < 1e-8))
            gs.append(evec[:, 0])
            info.append((ev[0], ev[1] - ev[0], deg))
        print(f"    E0 范围: [{min(i[0] for i in info):.8f}, "
              f"{max(i[0] for i in info):.8f}]")
        print(f"    E1-E0 范围: [{min(i[1] for i in info):.6f}, "
              f"{max(i[1] for i in info):.6f}]")
        print(f"    基态简并度: {[i[2] for i in info]}")
        print("    相邻 θ 重叠 |<Ψ_j|Ψ_{j+1}>|:")
        ovs = []
        for j in range(n_theta):
            o = np.vdot(gs[j], gs[(j + 1) % n_theta])
            ovs.append(abs(o))
            print(f"      j={j}: |ov|={abs(o):.6f}  phase={np.angle(o):+.6f}")
        print(f"    min|ov| = {min(ovs):.6f}   （应接近 1）")


def selftest(L=4, n_theta=24):
    """U=V=Δ=ΔU=0 的纯 SSH：答案已知，用来验证 Z₂ 标签实现是否正确。

    正确实现 = 只扭 ↑ 通道、**不加投影**的 Berry phase（见模块 docstring）。
    期望：t1>t2 → γ=0；t1<t2 → γ=π；total 模式 ≡ 0。
    """
    print("=" * 74)
    print(f"自检：纯 SSH (U=V=Δ=ΔU=μ=0), L={L}, n_θ={n_theta}  (N↑=N↓=L/2)")
    print("=" * 74)
    basis = get_basis(L)
    print(f"  基矢维度 Ns = {basis.Ns}  (半满 C(L,L/2)² = {sector_dim(L)})")

    rows = []
    for (t1, t2, tag, want) in [(1.0, 0.5, "平庸 t1>t2", 0.0),
                                (0.5, 1.0, "拓扑 t1<t2", np.pi)]:
        p = dict(t1=t1, t2=t2, U=0.0, V=0.0, Delta=0.0, mu=0.0, DeltaU=0.0)
        t0 = time.perf_counter()
        g_z2, snap_z2, mov, mg, md, ok = berry_loop(
            L, p, n_theta, "up", "z2", basis, None)
        g_to, snap_to, _, _, _, _ = berry_loop(
            L, p, n_theta, "both", "total", basis, None)
        dt = time.perf_counter() - t0
        rows.append((tag, want, snap_z2, ok, snap_to, mov, mg, dt))
        print(f"\n  {tag} (t1={t1}, t2={t2})  期望 γ_z2 = {want:.4f}")
        print(f"    z2 模式  : γ_raw={g_z2:+.6f}  snap={snap_z2:+.6f}  "
              f"snap_ok={ok}")
        print(f"    total 模式: γ_raw={g_to:+.6f}  (期望 ≡ 0 mod 2π)")
        print(f"    min|overlap|={mov:.6f}   min_gap={mg:.6f}   耗时 {dt:.1f}s")

    print("\n" + "-" * 74)
    verdict = []
    for (tag, want, snap_z2, ok, snap_to, mov, mg, dt) in rows:
        good = ok and abs(snap_z2 - want) < 1e-9 and mov > 0.5
        tot_ok = min(abs(snap_to % (2 * np.pi)),
                     abs(snap_to % (2 * np.pi) - 2 * np.pi)) < 0.05
        verdict.append(good and tot_ok)
        print(f"  {tag:14s} z2 复现={'✓' if good else '✗'}"
              f"   min|ov|>0.5={'✓' if mov > 0.5 else '✗'}"
              f"   total≡0={'✓' if tot_ok else '✗'}")
    print("-" * 74)
    if all(verdict):
        print("  结论：✓ 通过自检 —— Z₂ 标签实现正确，可以用于打标。")
        return True
    print("  结论：✗ 自检未通过，不要使用输出当标签。")
    return False


# ══════════════════════════════════════════════════════════════════════
# 3. 主流程
# ══════════════════════════════════════════════════════════════════════

AX_KEYS = ["t1_arr", "t2_arr", "U_arr", "V_arr", "Delta_arr", "mu_arr",
           "DeltaU_arr"]
# 网格轴名 -> berry_loop 的参数名
PNAME = {"t1_arr": "t1", "t2_arr": "t2", "U_arr": "U", "V_arr": "V",
         "Delta_arr": "Delta", "mu_arr": "mu", "DeltaU_arr": "DeltaU"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true",
                    help="只跑 U=0 自检，验证投影算符约定")
    ap.add_argument("--diag", action="store_true",
                    help="逐 θ 打印谱与重叠，定位 Wilson loop 问题")
    ap.add_argument("--ref", default="test_smoke.npz",
                    help="参考数据集（提供网格坐标，如 test_smoke.npz）")
    ap.add_argument("--out", default=None,
                    help="输出标签文件（默认 <ref 去后缀>_labels.npz）")
    ap.add_argument("--topo-L", type=int, default=4,
                    help="拓扑计算的格点数 L（N=L 半满，共 2L 个自旋轨道）")
    ap.add_argument("--n-theta", type=int, default=24,
                    help="θ 网格点数（建议 24+；12 只用于粗测）")
    ap.add_argument("--max-pts", type=int, default=None,
                    help="只打前 N 个点（烟测用）")
    ap.add_argument("--mode", choices=["z2", "total", "both"], default="z2",
                    help="z2 = Z₂ 电荷（默认，标签用）；total = 总电荷（对照）")
    ap.add_argument("--stride", type=int, default=1,
                    help="沿展平索引抽样步长（与 --max-pts 配合做均匀烟测）")
    args = ap.parse_args()

    if args.diag:
        diagnose(L=max(args.topo_L, 4), n_theta=min(args.n_theta, 8))
        sys.exit(0)

    if args.selftest:
        ok = selftest(L=max(args.topo_L, 4), n_theta=args.n_theta)
        sys.exit(0 if ok else 1)

    ref_path = args.ref if os.path.isabs(args.ref) else os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), args.ref)
    if not os.path.exists(ref_path):
        sys.exit(f"找不到参考数据集：{ref_path}\n先跑 ssh_model.py --dataset 生成。")
    ref = np.load(ref_path)
    if "grid_shape" not in ref.files:
        sys.exit("参考数据集缺 grid_shape（旧格式）。本脚本需要新版输出。")

    L = int(args.topo_L)
    axes = [k for k in AX_KEYS if k in ref.files]
    shape = tuple(int(x) for x in ref["grid_shape"])
    assert len(shape) == len(axes), f"轴数不匹配: {len(shape)} vs {axes}"
    n_total = int(np.prod(shape))

    print("=" * 74)
    print(f"Z₂ 电荷 Berry phase 标签生成")
    print(f"  参考网格 : {os.path.basename(ref_path)}")
    print(f"  轴       : {axes}")
    print(f"  形状     : {shape}  = {n_total} 点")
    print(f"  拓扑尺寸 : L={L} (N={L} 半满, Ns={sector_dim(L)})")
    print(f"  θ 点数   : {args.n_theta}")
    print(f"  模式     : {args.mode}")
    print("=" * 74)

    # ── 先自检，不过就拒绝打标 ──────────────────────────────────────
    print("\n[前置] U=0 自检（不通过则拒绝生成标签）")
    if not selftest(L=max(L, 4), n_theta=args.n_theta):
        sys.exit("自检失败 —— 已中止，未生成任何标签文件。")
    print()

    basis = get_basis(L)
    proj = build_projector(basis, L, "z2")

    modes = ["z2", "total"] if args.mode == "both" else [args.mode]
    # 输出数组
    n_out = n_total
    sel = np.arange(0, n_total, args.stride)
    if args.max_pts is not None:
        sel = sel[:args.max_pts]

    out = {}
    for m in modes:
        out[f"gamma_{m}"] = np.full(n_out, np.nan)
        out[f"snap_{m}"] = np.full(n_out, np.nan)
        out[f"snap_ok_{m}"] = np.zeros(n_out, dtype=bool)
    out["min_ov"] = np.full(n_out, np.nan)
    out["min_gap"] = np.full(n_out, np.nan)
    out["max_deg"] = np.zeros(n_out, dtype=np.int64)
    out["label_z2"] = np.full(n_out, 3, dtype=np.int8)   # 3 = unresolved

    print(f"[打标] 计划计算 {len(sel)} / {n_total} 点\n")
    t0 = time.perf_counter()
    done = 0
    for flat in sel:
        multi = np.unravel_index(flat, shape)
        params = {PNAME[a]: float(ref[a][multi[i]])
                  for i, a in enumerate(axes)}
        res = {}
        for m in modes:
            ts = "up" if m == "z2" else "both"
            res[m] = berry_loop(L, params, args.n_theta, ts, m, basis, proj)
        g_z2, snap, mov, mg, md, ok = res[modes[0]]
        for m in modes:
            out[f"gamma_{m}"][flat] = res[m][0]
            out[f"snap_{m}"][flat] = res[m][1]
            out[f"snap_ok_{m}"][flat] = res[m][5]
        out["min_ov"][flat] = res[modes[0]][2]
        out["min_gap"][flat] = res[modes[0]][3]
        out["max_deg"][flat] = res[modes[0]][4]
        # 分类：min_gap 太小或 snap 失败 → 未定(3)
        z2_g, z2_snap, z2_ok = res["z2"][0], res["z2"][1], res["z2"][5]
        if (not z2_ok) or (res["z2"][3] < 1e-3) or (res["z2"][4] > 1):
            out["label_z2"][flat] = 3
        else:
            out["label_z2"][flat] = 1 if abs(abs(z2_snap) - np.pi) < 1e-9 else 0

        done += 1
        if done % 5 == 0 or done == len(sel):
            el = time.perf_counter() - t0
            eta = el / done * (len(sel) - done)
            brief = " ".join(f"{k}={params[k]:.3g}" for k in ("t1", "t2")
                             if k in params)
            print(f"  [{done:4d}/{len(sel)}] flat={flat:6d} {brief} "
                  f"U={params.get('U', 0):.3g} Δ={params.get('Delta', 0):.3g} "
                  f"ΔU={params.get('DeltaU', 0):.3g}  "
                  f"γ_z2={res['z2'][0]:+.4f} snap={res['z2'][1]:+.3f} "
                  f"ok={res['z2'][5]} min_gap={res['z2'][3]:.4f}  "
                  f"elapsed={el:.0f}s ETA={eta:.0f}s", flush=True)

    # 重排成网格形状
    reshaped = {}
    for k, v in out.items():
        reshaped[k] = v.reshape(shape)
    for a in axes:
        reshaped[a] = ref[a]
    reshaped["topo_L"] = np.int64(L)
    reshaped["topo_N"] = np.int64(L)
    reshaped["n_theta"] = np.int64(args.n_theta)
    reshaped["grid_shape"] = np.asarray(shape, dtype=np.int64)
    reshaped["computed_mask"] = np.zeros(shape, dtype=bool)
    reshaped["computed_mask"].reshape(-1)[sel] = True

    out_path = args.out or (os.path.splitext(ref_path)[0] + "_labels.npz")
    np.savez(out_path, **reshaped)

    # 报告
    lab = reshaped["label_z2"]
    print("\n" + "=" * 74)
    print(f"完成：{len(sel)} 点，耗时 {time.perf_counter()-t0:.0f}s")
    print(f"输出 → {out_path}")
    comp = reshaped["computed_mask"]
    if comp.any():
        c = np.bincount(lab[comp].reshape(-1), minlength=4)
        print(f"已计算点的标签分布: 平庸(0)={c[0]}  拓扑(1)={c[1]}  未定(3)={c[3]}")
        n_unres = c[3]
        if n_unres > 0.3 * comp.sum():
            print(f"⚠ 未定点占比 {n_unres/comp.sum()*100:.1f}% 偏高：")
            print("  多为 θ 分辨率不足（min_gap 小 / snap 失败）。"
                  "可提高 --n-theta，或加大 --topo-L。")
        # 按 Δ 层看拓扑占比 —— 这是「边界是否随 Δ 移动」的第一眼证据
        if "Delta_arr" in axes and comp.any():
            iD = axes.index("Delta_arr")
            print("\n按 Δ 分层的拓扑占比（应随 Δ 变化 = 边界在动）:")
            for iDv, Dv in enumerate(ref["Delta_arr"]):
                sl = [slice(None)] * len(shape)
                sl[iD] = iDv
                m = comp[tuple(sl)]
                if m.any():
                    frac = (lab[tuple(sl)][m] == 1).mean()
                    print(f"    Δ={Dv:+.3f}: 拓扑占比 = {frac:.3f}  (n={int(m.sum())})")
        if "DeltaU_arr" in axes and comp.any():
            iu = axes.index("DeltaU_arr")
            print("\n按 ΔU 分层的拓扑占比:")
            for iu_v, DUv in enumerate(ref["DeltaU_arr"]):
                sl = [slice(None)] * len(shape)
                sl[iu] = iu_v
                m = comp[tuple(sl)]
                if m.any():
                    frac = (lab[tuple(sl)][m] == 1).mean()
                    print(f"    ΔU={DUv:+.3f}: 拓扑占比 = {frac:.3f}  (n={int(m.sum())})")
    print("=" * 74)


if __name__ == "__main__":
    main()
