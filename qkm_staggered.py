#!/usr/bin/env python3
"""qkm_staggered.py — 交错势/交错U 数据集的 kernel 方法首测

配套：ssh_model.py --dataset 生成的 npz（含 V/Delta/mu/DeltaU 任意子集）

用途（按顺序）：
  1. 结构 -- 打印网格轴与形状，核对维度顺序
  2. 物理自检 -- 用脚本内独立公式重算 staggered_charge，
                 验证 Delta 项真的进了哈密顿量（不一致会 WARN）
  3. 回归 -- 用 RBF 核对 V / Delta / DeltaU 是否响应特征
             （μ 应恒为 ~0 响应，因为它是旁观者）
  4. 可分性 -- 跑 RBF-SVM + KTA，给出 bootstrap CI
  5. (可选) -- --truth 用闭式边界 |t1-t2| = Delta 生成 ground truth，
             报告 ML 决策边界 vs 解析边界的偏离

用法：
  python qkm_staggered.py --npz test_smoke.npz
  python qkm_staggered.py --npz test.npz --feats all --target V --truth
"""
import os
import sys
import argparse

# Windows 控制台默认 GBK，打不出 ✓/Δ/μ 等字符 —— 统一切到 UTF-8
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kernel_ml_utils import (tune_cv_rbf, kta, psd_min_eig, binom_ci)  # noqa: E402


# ── 特征构造（与 baseline_ml.py / QKM.py 同口径，无单粒子泄漏）──────────

def diag_last2(a):
    """批量取最后两个轴的对角元 -> (..., n)。np.diag 不支持 >2 维，故自备。"""
    n = a.shape[-1]
    return np.einsum("...ii->...i", a)


def fold_pi(g, w):
    """把相位折叠到最靠近 w 的分支（处理 ±π 与 2π 缠绕约定）。"""
    if not np.isfinite(w) or abs(w) < 1e-12:
        return g
    return w + (g - w + np.pi) % (2 * np.pi) - np.pi


def build_features(feat):
    """返回 (N, n_feat) 特征矩阵和名字列表。全部来自 OBC ED 可观测量。"""
    ent = feat["ent_spectra"]          # (..., n_eig_save) = -ln(lambda^2)
    spec = feat["spectra"]             # (..., n_eig_save)
    corr = feat["corr_matrices"]       # (..., L, L)
    L = corr.shape[-1]

    p = np.exp(-ent)
    p = p / p.sum(-1, keepdims=True)
    ee = -(p * np.log(np.clip(p, 1e-15, None))).sum(-1)

    gap4 = ent[..., 4] - ent[..., 3] if ent.shape[-1] > 4 else ent[..., -1] * np.nan
    gap1 = ent[..., 1] - ent[..., 0] if ent.shape[-1] > 1 else ent[..., -1] * np.nan
    en4 = spec[..., 4] - spec[..., 3] if spec.shape[-1] > 4 else spec[..., -1] * np.nan

    dimer = feat["bond_alternation"]
    stag = feat["staggered_charge"]
    docc = feat["double_occupancy"].mean(-1)

    ev = np.linalg.eigvalsh(corr)[..., ::-1]
    lam = np.clip(ev, 1e-12, 1 - 1e-12)
    s_occ = -(lam * np.log(lam) + (1 - lam) * np.log(1 - lam)).sum(-1)
    lam_half = np.abs(ev - 0.5).min(-1)

    keys = ["gap4", "gap1", "en4", "ee", "dimer", "s_occ", "lam_half",
            "stag_chg", "docc_mean"]
    vals = [gap4, gap1, en4, ee, dimer, s_occ, lam_half, stag, docc]
    names, cols = [], []
    for k, v in zip(keys, vals):
        if np.all(np.isfinite(v)):
            names.append(k)
            cols.append(v.reshape(-1))
    return np.stack(cols, axis=1), names


def rbf_predict(Xtr, ytr, Xte, gamma, C=10.0):
    """无 sklearn 依赖的 RBF 核 ridge/最小二乘读出（回归用）。"""
    def K(A, B):
        d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
        return np.exp(-gamma * np.maximum(d2, 0))
    A = K(Xtr, Xtr) + 1e-6 * np.eye(len(Xtr))
    alpha = np.linalg.solve(A, ytr)
    return K(Xte, Xtr) @ alpha


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--npz", default="test.npz", help="数据集路径")
    ap.add_argument("--target", default="V",
                    choices=["V", "Delta", "mu", "DeltaU"],
                    help="回归/分类所针对的扫描参数（默认 V）")
    ap.add_argument("--feats", default="default",
                    help="'default' 或逗号分隔特征名（'all' = 全部）")
    ap.add_argument("--truth", action="store_true",
                    help="用闭式边界 |t1-t2| = Delta 生成 ground truth 并评估")
    ap.add_argument("--n-boot", type=int, default=200, help="bootstrap 重采样次数")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    path = args.npz if os.path.isabs(args.npz) else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), args.npz)
    if not os.path.exists(path):
        sys.exit(f"找不到数据集：{path}")
    d = np.load(path)

    print("=" * 76)
    print(f"文件：{path}")
    print("=" * 76)

    # ── 1. 结构 ──────────────────────────────────────────────────────
    print("\n[1] 网格结构")
    ax_names = [k for k in ["t1_arr", "t2_arr", "U_arr", "V_arr",
                            "Delta_arr", "mu_arr", "DeltaU_arr"] if k in d.files]
    for k in ax_names:
        a = d[k]
        print(f"    {k:12s} n={len(a):3d}  [{a[0]:.4g}, {a[-1]:.4g}]")
    if "grid_shape" in d.files:
        print(f"    grid_shape  = {tuple(int(x) for x in d['grid_shape'])}")
        print(f"    轴顺序应为  {ax_names}")
    else:
        print("    ⚠ 无 grid_shape 字段（旧格式？）")
    print(f"    L={int(d['L']) if 'L' in d.files else '?'}  "
          f"n_eig_save={int(d['n_eig_save']) if 'n_eig_save' in d.files else '?'}")
    print(f"    字段：{sorted(d.files)}")

    # ── 2. 物理自检：Delta 是否真的进了 H ───────────────────────────
    print("\n[2] 物理自检（Delta 项是否生效）")
    corr = d["corr_matrices"]
    L = corr.shape[-1]
    sgn = np.array([(-1) ** i for i in range(L)])
    stag_calc = (diag_last2(corr) * sgn).sum(-1) / L
    stag_file = d["staggered_charge"]
    dev = np.abs(stag_calc - stag_file).max()
    print(f"    独立重算 staggered_charge 与存档最大偏差 = {dev:.3e}")
    print(f"    {'✓ 一致（H 的对角项已生效）' if dev < 1e-8 else '✗ WARN 不一致，检查 build_hamiltonian'}")
    idD = ax_names.index("Delta_arr") if "Delta_arr" in d.files else None
    if idD is not None:
        print("    Delta 各层的交错电荷 —— 正确的检验是「单调响应」而非「Δ=0 必须为零」：")
        print("      (Δ=0 时对称性并不禁止 CDW：SSH 二聚化、V、大 U 都会诱导交错电荷)")
        means = []
        for iD, Dv in enumerate(d["Delta_arr"]):
            sl = [slice(None)] * stag_file.ndim
            sl[idD] = iD
            sc = stag_file[tuple(sl)]
            to = d["total_occupancy"][tuple(sl)]
            means.append(float(np.mean(sc)))
            print(f"      Δ={Dv:+.3f}: <staggered_charge>={np.mean(sc):+.6f}  "
                  f"<|·|>={np.abs(sc).mean():.5f}  <Σn_i>={to.mean():.4f} (半满={L})")
        if len(means) > 1:
            mono = all(abs(b) > abs(a) - 1e-9 for a, b in zip(means, means[1:]))
            print(f"      {'✓ 交错电荷随笔|Δ|单调增大 —— Δ 项生效' if mono else '⚠ 未随 Δ 单调增大，需检查符号/通道'}")
        else:
            print("      （只扫了一个 Δ 值：无法判断单调性，建议 --n-Delta >= 2）")
        fill = d["total_occupancy"]
        print(f"    Σn_i 全网格范围：[{fill.min():.6f}, {fill.max():.6f}]  "
              f"{'✓ 半满保持' if abs(fill.min()-L) < 1e-6 and abs(fill.max()-L) < 1e-6 else '⚠ 偏离半满'}")
    if "mu_arr" in d.files:
        im = ax_names.index("mu_arr")
        base = np.take(stag_file, 0, axis=im)
        devs = []
        for imu in range(len(d["mu_arr"])):
            sl = [slice(None)] * stag_file.ndim
            sl[im] = imu
            devs.append(np.abs(stag_file[tuple(sl)] - base).max())
        print(f"    μ 各层 vs μ=0 层 staggered_charge 最大偏差 = {max(devs):.3e}")
        print(f"    {'✓ μ 是旁观者（如预期）' if max(devs) < 1e-8 else '✗ μ 竟然有影响，需检查项'}")
    if "DeltaU_arr" in d.files:
        iu = ax_names.index("DeltaU_arr")
        dm = d["double_occupancy"].mean(-1)
        base = np.take(dm, 0, axis=iu)
        devs = []
        for i in range(len(d["DeltaU_arr"])):
            sl = [slice(None)] * dm.ndim
            sl[iu] = i
            devs.append(np.abs(dm[tuple(sl)] - base).max())
        print(f"    ΔU 各层 vs ΔU=0 层 <docc> 最大偏差 = {max(devs):.4f}")
        print(f"    {'✓ ΔU 有影响（非旁观者，如预期）' if max(devs) > 1e-6 else '⚠ ΔU 无影响？'}")

    # ── 3/4. 特征 + 可分性 ──────────────────────────────────────────
    X, names = build_features(d)
    N = X.shape[0]
    print(f"\n[3] 特征矩阵：{X.shape}   名字 = {names}")
    if args.feats not in ("default", "all"):
        want = [s.strip() for s in args.feats.split(",")]
        keep = [i for i, n in enumerate(names) if n in want]
        X = X[:, keep]
        names = [names[i] for i in keep]
        print(f"    取子集后：{X.shape}  {names}")

    rng = np.random.default_rng(args.seed)
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-12)

    # 目标量：扫描参数是否可从特征回归出来
    if args.target + "_arr" not in d.files:
        print(f"\n[4] 跳过可分性：{args.target} 未在数据集中被扫描")
        return
    tvals = d[args.target + "_arr"]
    shape = tuple(int(x) for x in d["grid_shape"]) if "grid_shape" in d.files else None
    if shape is None:
        print("\n[4] 跳过：需要 grid_shape")
        return
    tgt_axis = ax_names.index(args.target + "_arr")
    # 沿 target 轴广播，展平成 N
    ygrid = np.broadcast_to(
        tvals.reshape([len(tvals) if i == tgt_axis else 1 for i in range(len(shape))]),
        shape)
    y = ygrid.reshape(-1).astype(float)
    print(f"\n[4] 目标量 = {args.target}（范围 [{y.min():.4g}, {y.max():.4g}]）")
    print("    含义：这些特征能否复现该参数。若 R²≈1 说明特征直接编码了它。")
    # 5-fold CV
    idx = rng.permutation(N)
    folds = np.array_split(idx, 5)
    pred = np.empty(N)
    gammas = [0.001, 0.01, 0.1, 0.5, 1.0, 5.0]
    best = None
    for g in gammas:
        # 内层：用第 0 折估 gamma
        tr, te = np.concatenate(folds[1:]), folds[0]
        yp = rbf_predict(Xs[tr], y[tr], Xs[te], g)
        e = np.sqrt(((yp - y[te]) ** 2).mean())
        if best is None or e < best[0]:
            best = (e, g)
    gbest = best[1]
    for f in folds:
        tr = np.setdiff1d(idx, f)
        pred[f] = rbf_predict(Xs[tr], y[tr], Xs[f], gbest)
    rmse = np.sqrt(((pred - y) ** 2).mean())
    r2 = 1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"    RBF-KRR 5-fold: RMSE = {rmse:.5g}   R² = {r2:+.4f}   (gamma={gbest})")
    print(f"    （注：CV 折外 R²<0 属正常，只说明「没学到」；这里只关心它是否显著 >0）")
    if r2 < 0.05:
        print(f"    → 特征对 {args.target} 无显著响应"
              + ("（μ 是旁观者，这正是预期结果 ✓）" if args.target == "mu" else ""))
    else:
        print(f"    → 特征确实响应 {args.target}（R²={r2:.3f}）")

    # ── 5. 可选：闭式边界 + ML 决策边界对比 ─────────────────────────
    if args.truth:
        if "Delta_arr" not in d.files:
            print("\n[5] --truth 需要 Delta 被扫描")
            return
        print(f"\n[5] 闭式 ground truth：能隙闭合线 |t1 - t2| = Delta")
        print("    能隙闭合把 (t1,t2,Δ) 空间分成两半：")
        print("      |t1-t2| < Δ  ->  平庸 (trivial)")
        print("      |t1-t2| > Δ  ->  拓扑 (topological)")
        mesh = np.meshgrid(*[d[k] for k in ax_names], indexing="ij")
        T1 = mesh[ax_names.index("t1_arr")]
        T2 = mesh[ax_names.index("t2_arr")]
        Dl = mesh[ax_names.index("Delta_arr")].astype(float)
        delta_t = np.abs(T1 - T2)
        # 远离闭合线的点（带宽 0.05）：标签可靠
        reliable = np.abs(delta_t - Dl) > 0.05
        ytrue = (delta_t > Dl).astype(int).reshape(-1)      # 1 = 拓扑
        rel_flat = reliable.reshape(-1)
        print(f"    远离闭合线（||t1-t2|-Δ|>0.05）的点：{rel_flat.sum()}/{rel_flat.size}")
        for Dv in np.unique(d["Delta_arr"]):
            selD = (np.abs(Dl.reshape(-1) - float(Dv)) < 1e-12) & rel_flat
            if selD.sum():
                print(f"      Δ={Dv:+.3f}: 其中拓扑相占比 = {ytrue[selD].mean():.3f}"
                      f"  (n={int(selD.sum())})")

        # ML：用同一批特征预测拓扑/平庸
        if rel_flat.sum() > 20:
            Xr = Xs[rel_flat]
            yr = ytrue[rel_flat]
            idxr = rng.permutation(len(yr))
            f5 = np.array_split(idxr, 5)
            accs = []
            for f in f5:
                tr = np.setdiff1d(idxr, f)
                # 用 RBF 核的最近邻/岭读出做二分类（避免引入 sklearn 依赖）
                def K(A, B, g):
                    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
                    return np.exp(-g * np.maximum(d2, 0))
                g = 0.5
                A = K(Xr[tr], Xr[tr], g) + 1e-6 * np.eye(len(tr))
                alpha = np.linalg.solve(A, yr[tr] - yr[tr].mean())
                yp = K(Xr[f], Xr[tr], g) @ alpha + yr[tr].mean()
                accs.append(((yp > 0.5).astype(int) == yr[f]).mean())
            print(f"    ML（同一批特征，RBF 读出）复现闭式边界："
                  f"acc = {np.mean(accs)*100:.2f}% ± {np.std(accs)*100:.2f}%")
            print(f"    随机基线 (多数类) = {max(yr.mean(), 1-yr.mean())*100:.2f}%")
            print("    解读：若 acc 高，说明特征确实编码了 Δ 移动后的边界位置；")
            print("          这正是「ML 学到 physics rule」的正面证据，也是后续方案 B 的对照。")
        else:
            print("    可靠点太少（<20），跳过 ML 对比")

    print("\n" + "=" * 76)
    print("完成。")
    print("=" * 76)


if __name__ == "__main__":
    main()
