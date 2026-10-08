"""相分类任务信息含量审计（2026-09-28）

对应文档：主线修正备忘_相分类信息含量审计_20260928.md
独立于项目环境，只需 numpy。直接运行即输出备忘 §1 表中全部数字。

结论摘要：
  F1  winding_number 随 U 变化 0/1183          → 标签 U 无损
  F2  逐 U 层标签分布全部 78/78/13             → 完全相同
  F6  winding_number ≡ sign(t2-t1)  100%       → 闭式一行
  F7  仅用 sign(t2-t1) 分类 acc=100%           → ML 贡献上界 = 该行 if
  F8  ee 随 U 变化 max|Δ|=0.6946               → 特征响应 U，标签不响应
  F9  13 个临界点恰为 t1=t2 对角线             → 边界点被排除出评分
  F10 min_gap 在 t1=t2 上 U=0/4 均为 0         → 能隙闭合线与 U 无关

用法：
    python audit_phase_label.py
    python audit_phase_label.py --data-dir <data_creation 路径>
"""
import os
import sys
import argparse

import numpy as np


def load(data_dir, name):
    p = os.path.join(data_dir, name)
    if not os.path.exists(p):
        sys.exit(f"缺少数据文件：{p}")
    return np.load(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--data-dir',
                    default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    help='data_creation 仓库根（默认脚本所在目录的上一级）')
    args = ap.parse_args()
    D = args.data_dir

    t = load(D, "topo_dataset_full.npz")
    f = load(D, "ssh_dataset_L8_labelgrid.npz")

    t1, t2, U = t['t1_vals'], t['t2_vals'], t['U_vals']
    gam, lab, snap, sok = t['gamma_up'], t['label'], t['snap_up'], t['snap_ok_up']
    W, zak = f['winding_number'], f['zak_phase']
    n_u = len(U)

    print("=" * 72)
    print("F1  标签是否随 U 变化")
    print("-" * 72)
    dlab = np.abs(lab[:, :, 1:].astype(int) - lab[:, :, :-1].astype(int)).max(axis=2)
    dw = np.abs(W[:, :, 1:].astype(int) - W[:, :, :-1].astype(int)).max(axis=2)
    print(f"  label 随 U 改变的 (t1,t2) 点数 : {(dlab > 0).sum()} / {len(t1)*len(t2)}")
    print(f"  winding 随 U 改变的点数        : {(dw > 0).sum()} / {W.size}")

    print("\n" + "=" * 72)
    print("F2  逐 U 层标签分布 (0=triv 1=topo 2=crit 3=unres)")
    print("-" * 72)
    for k, u in enumerate(U):
        c = np.bincount(lab[:, :, k].flatten(), minlength=4)
        print(f"  U={u:5.2f}   0:{c[0]:4d}  1:{c[1]:4d}  2:{c[2]:4d}  3:{c[3]:4d}")

    print("\n" + "=" * 72)
    print("F3/F4  U 是否携带标签信息")
    print("-" * 72)
    y = W.reshape(-1)
    Uc = np.repeat(np.repeat(U[None, :], len(t1), 0)[None, :, :], len(t2), 0).reshape(-1)
    for u in U:
        m = Uc == u
        print(f"  U={u:5.2f}   topo 比例 = {y[m].mean():.4f}")
    print("  → 各层完全相同 = 标签与 U 严格独立")

    print("\n" + "=" * 72)
    print("F5  特征文件 zak_phase 是否随 U 变化")
    print("-" * 72)
    dz = np.abs(zak[:, :, 1:] - zak[:, :, :-1]).max(axis=2)
    print(f"  相邻 U 层 |Δzak_phase| max = {dz.max():.6e}   mean = {dz.mean():.6e}")
    print("  （单粒子量，by construction 与 U 无关）")

    print("\n" + "=" * 72)
    print("F6/F7  标签是否等价于闭式阈值 sign(t2-t1)")
    print("-" * 72)
    A, B = np.meshgrid(t1, t2, indexing='ij')
    pred = (B > A).astype(int)[:, :, None]
    print(f"  winding == sign(t2-t1) 一致率 : {(pred == W).mean()*100:.1f}%")
    print(f"  仅用 sign(t2-t1) 分类 acc     : {(pred == W).mean()*100:.1f}%  (n={W.size})")
    print("  → ML 的贡献上界 = 这一行 if")

    print("\n" + "=" * 72)
    print("F8  特征端确实响应 U（Hubbard 只动特征，不动标签）")
    print("-" * 72)
    ent = f['ent_spectra']
    p = np.exp(-ent)
    p = p / p.sum(-1, keepdims=True)
    ee = -(p * np.log(p + 1e-300)).sum(-1)
    de = np.abs(ee[:, :, 1:] - ee[:, :, :-1]).max(axis=2)
    print(f"  ee 范围 {ee.min():.4f} ~ {ee.max():.4f}")
    print(f"  相邻 U 层 |Δee| max = {de.max():.4f}   mean = {de.mean():.4f}")
    for k, u in [(0, U[0]), (n_u - 1, U[-1])]:
        a = ee[:, :, k][W[:, :, k] == 0]
        b = ee[:, :, k][W[:, :, k] == 1]
        print(f"  U={u:4.2f}  平庸 {a.mean():.3f}±{a.std():.3f}   拓扑 {b.mean():.3f}±{b.std():.3f}")

    print("\n" + "=" * 72)
    print("F9  临界点位置（是否恰为 t1=t2 对角线）")
    print("-" * 72)
    crit = lab == 2
    th = np.where(crit)
    uniq = sorted(set(zip(np.round(t1[th[0]], 3), np.round(t2[th[1]], 3))))
    print(f"  label==2 点数 = {crit.sum()}，去重后 (t1,t2) 数 = {len(uniq)}")
    print(f"  是否全部落在 t1=t2 : {all(abs(a-b) < 1e-9 for a, b in uniq)}")
    off = ~np.eye(len(t1), dtype=bool)
    print(f"  排除临界点后 sign(t2-t1) 在离对角点上的 acc = "
          f"{(pred[:, :, 0][off] == W[:, :, 0][off]).mean()*100:.1f}%  (n={off.sum()})")
    print("  → 最难的边界点被排除在评分之外")

    print("\n" + "=" * 72)
    print("F10  能隙闭合线是否随 U 移动")
    print("-" * 72)
    d = np.arange(len(t1))
    for k, u in [(0, U[0]), (n_u - 1, U[-1])]:
        mg = t['min_gap'][d, d, k]
        print(f"  U={u:4.2f}  t1=t2 上 min_gap: max={mg.max():.4f}  "
              f"全为0={bool(np.allclose(mg, 0))}")

    print("\n" + "=" * 72)
    print("F11  γ_up 的数值质量（U 依赖分解：约定伪影 vs 有限尺寸涨落）")
    print("-" * 72)
    raw = np.abs(gam[:, :, 1:] - gam[:, :, :-1]).max(axis=2)
    folded = np.abs((gam[:, :, 1:] - gam[:, :, :-1] + np.pi) % (2 * np.pi) - np.pi).max(axis=2)
    resid = np.minimum(np.abs(gam), np.abs(np.abs(gam) - np.pi))
    print(f"  原始 |Δγ_up| max = {raw.max():.4f}  ← 主要来自 π vs -π 约定（≈2π 量级）")
    print(f"  折叠后|Δγ_up| max = {folded.max():.4f}")
    print(f"  γ_up 到最近 0/π 的残差: max = {resid.max():.4f}  mean = {resid.mean():.4f}")
    print("  解读：约定伪影消除后仍有 ~0.06 rad 量级涨落，来源是 L=4 有限尺寸 +")
    print("        临界点能隙闭合处相位不量子化，而非 U 的物理效应（见 F1/F2：标签零变化）")
    print(f"  snap_ok 比例 = {sok.mean():.4f}")
    print("=" * 72)


if __name__ == '__main__':
    main()
