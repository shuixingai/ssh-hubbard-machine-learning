#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
nh_ssh_gbz_check.py  --  单粒子非厄米 SSH：GBZ / 非布洛赫缠绕数 / 相边界 独立核验
================================================================================
目的：动手改数据生成模块之前，把「非厄米量子力学框架」这一层用**可对撞的闭式答案**
      钉死。每条判据都用**至少两条互相独立**的路径给出，并互相比对。

模型（Yao & Wang, PRL 121, 086803 (2018) 约定；胞内非互易 + 胞间互易）
    H(beta) = [[0, Rp], [Rm, 0]]
      Rp(beta) = (t1 + g/2) + t2 * beta^-1 + t3 * beta
      Rm(beta) = (t1 - g/2) + t2 * beta   + t3 * beta^-1
      E^2 = Rp * Rm
    g = gamma。文献 t2=1, g=4/3 时真实相变点 t1 = sqrt(1 + (2/3)^2) = 1.201850...

核验项
  A. OBC 谱实/复 ⇔ |t1| > g/2；并用**逐元素**相似变换（良态）复核
  B. GBZ 半径闭式 r = sqrt(|t1-g/2| / |t1+g/2|)（Y-W Eq.13）——只对**体态**成立
  C. 非布洛赫缠绕数 W：四条独立路径互撞（相位积分 / 多项式零点 / OBC 零模 / 约化厄密）
  D. 负对照：朴素 Bloch（积分圆取单位圆）
  E. |t2| < g/2 分支：四个相变点
  F. t3 != 0：GBZ 不再是圆
  G. 规范约化：S^-1 H S 逐元素等于约化厄密模型

⚠️ 两个已记录的数值陷阱（见本文件末 §陷阱）：
   T1. 强非正规矩阵的 OBC 谱**本征值数值误差极大**（L=60 时可达 1e-6），
       远超边缘态劈裂 ~r^L ⇒ **不能用 |E|<tol 直接数零模**。用「min|E| 随 L 的衰减」。
   T2. GBZ 判据 |b1|=|b2| **只对体态成立**，边缘态**不在** GBZ 上（Y-W 原文明确）。
"""
import math
import sys

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

PASS, FAIL = "  [OK] ", "  [!!] "
_issues = []


def check(name, cond, detail=""):
    print(f"{PASS if cond else FAIL}{name}{('  ' + detail) if detail else ''}")
    if not cond:
        _issues.append(name)
    return cond


def banner(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


# ============================================================================
# 构造
# ============================================================================
def build_obc(L, t1, t2, g, t3=0.0):
    """OBC 实空间 H，(2L)x(2L)，complex。A_n=2n, B_n=2n+1。
    t3 采用简单截断（两端都在链内的键才保留）。"""
    H = np.zeros((2 * L, 2 * L), dtype=complex)
    for n in range(L):
        H[2 * n, 2 * n + 1] += t1 + g / 2.0       # B_n -> A_n
        H[2 * n + 1, 2 * n] += t1 - g / 2.0       # A_n -> B_n
    for n in range(L - 1):
        H[2 * n + 2, 2 * n + 1] += t2             # B_n -> A_{n+1}
        H[2 * n + 1, 2 * n + 2] += t2             # A_{n+1} -> B_n
        H[2 * n, 2 * n + 3] += t3                 # B_{n+1} -> A_n
        H[2 * n + 3, 2 * n] += t3                 # A_n -> B_{n+1}
    return H


def build_herm_reduced(L, t1e, t2):
    """t3=0 且 t2 互易时的约化厄密 SSH（胞内 t1e，胞间 t2）。"""
    return build_obc(L, t1e, t2, 0.0)


def gbz_radius(t1, g):
    """Y-W Eq.(13)"""
    return math.sqrt(abs(t1 - g / 2.0) / abs(t1 + g / 2.0))


def t1_true(t2, g):
    """Y-W Eq.(5)"""
    return math.sqrt(t2 ** 2 + (g / 2.0) ** 2)


def t1_true2(t2, g):
    """Y-W Eq.(14) 第二支（仅 |t2| < g/2 时存在）"""
    return math.sqrt((g / 2.0) ** 2 - t2 ** 2)


# ============================================================================
# 非布洛赫缠绕数
# ============================================================================
def _wind_circle(Rfun, radius, N=262144):
    """C1: 圆上相位积分（含 beta=0 极点贡献）。"""
    th = np.linspace(0.0, 2.0 * np.pi, N, endpoint=True)
    z = Rfun(radius * np.exp(1j * th))
    ph = np.unwrap(np.angle(z))
    return (ph[-1] - ph[0]) / (2.0 * np.pi)


def W_numeric(t1, t2, g, t3=0.0):
    """C1: W = -(w+ - w-)/2，C_beta = |beta|=r 的圆。返回 (W, w+, w-, r)"""
    r = gbz_radius(t1, g)
    wp = _wind_circle(lambda b: (t1 + g / 2.0) + t2 / b + t3 * b, r)
    wm = _wind_circle(lambda b: (t1 - g / 2.0) + t2 * b + t3 / b, r)
    return -(wp - wm) / 2.0, wp, wm, r


def W_polyroots(t1, t2, g):
    """C2: 零点计数（仅 t3=0）。R+ = (A b + t2)/b  → 1 个 beta^-1 极点；
    R- = (t2 b + B)/t2 的多项式... R- = (B + t2 b) → 无极点。"""
    assert True
    r = gbz_radius(t1, g)
    A, B = t1 + g / 2.0, t1 - g / 2.0
    # R+ = (A*beta + t2)/beta  : 极点 1 个（t2 != 0），零点 -t2/A
    wp = (1 if abs(-t2 / A) < r else 0) - 1
    # R- = B + t2*beta         : 无极点，零点 -B/t2
    wm = (1 if abs(-B / t2) < r else 0)
    return -(wp - wm) / 2.0, wp, wm


def W_analytic(t1, t2, g):
    r = gbz_radius(t1, g)
    wp = (1 if t2 / abs(t1 + g / 2.0) < r else 0) - 1
    wm = (1 if abs(t1 - g / 2.0) / abs(t2) < r else 0)
    return -(wp - wm) / 2.0


def has_edge_mode(t1, t2, g, t3=0.0, L_small=20, L_big=120, ratio_thresh=0.20):
    """C3: min|E| 随 L 是否指数衰减（规避 T1 陷阱）。"""
    m_small = np.min(np.abs(np.linalg.eigvals(build_obc(L_small, t1, t2, g, t3))))
    m_big = np.min(np.abs(np.linalg.eigvals(build_obc(L_big, t1, t2, g, t3))))
    return (m_big / m_small) < ratio_thresh, m_small, m_big


# ============================================================================
banner("A. OBC 谱实/复 ⇔ |t1| > g/2（Y-W Eq.15）；并用良态相似变换复核")
L = 60
t2, g = 1.0, 4.0 / 3.0
print("  A1| max|Im E| （注意：强非正规 ⇒ 数值误差大，见 T1）")
a1_ok = True
for t1 in [0.10, 0.40, 0.60, 0.70, 1.00, 1.20, 1.30, 2.00]:
    ev = np.linalg.eigvals(build_obc(L, t1, t2, g))
    mi = float(np.max(np.abs(ev.imag)))
    pred_real = abs(t1) > g / 2.0
    got_real = mi < 5e-3            # 阈值取「分离两相」，不取机器精度（T1）
    print(f"    t1={t1:6.4f}  g/2={g/2:.4f}  max|Im E|={mi:.3e}   "
          f"预测谱实={'是' if pred_real else '否'}  实测={'是' if got_real else '否'}")
    a1_ok &= (pred_real == got_real)
check("A1: 实/复谱 与 |t1|>g/2 判据一致（阈值 5e-3）", a1_ok)


def gauge_S(L, t1, g):
    """Y-W 的 S = diag(1, r, r, r^2, r^2, ..., r^{L-1}, r^{L-1}, r^L)"""
    r = gbz_radius(t1, g)
    d = np.empty(2 * L)
    for n in range(L):
        d[2 * n] = r ** n
        d[2 * n + 1] = r ** (n + 1)
    return np.diag(d)


print("\n  A2| 良态复核：逐元素 S^-1 H S == 约化厄密模型（无本征值参与）")
a2_ok = True
for t1 in [0.80, 1.00, 1.50, 2.00]:
    S = gauge_S(L, t1, g)
    t1e = math.sqrt(t1 ** 2 - g ** 2 / 4.0)
    A = np.linalg.inv(S) @ build_obc(L, t1, t2, g) @ S
    B = build_herm_reduced(L, t1e, t2)
    dev = float(np.max(np.abs(A - B)))
    herm = float(np.max(np.abs(A - A.conj().T)))
    print(f"    t1={t1:5.2f}  t1_eff={t1e:.9f}  max|S^-1 H S - H_herm| = {dev:.3e}"
          f"   max|A - A^dag| = {herm:.3e}")
    a2_ok &= dev < 1e-12
check("A2: 逐元素规范等价（|t1|>g/2 且 t3=0）", a2_ok)

# ----------------------------------------------------------------------------
banner("B. GBZ 半径 r = sqrt(|t1-g/2|/|t1+g/2|)（Y-W Eq.13）")
print("  B1| 独立路径：Y-W Eq.15 的**显式闭式** E^2(k) 是否等于以 beta=r*e^{ik} 代入 Rp*Rm。")
print("      Eq.15 是 Y-W 用另一种方式（sqrt|t1^2-g^2/4| + sgn）推出的，故这是真交叉验证。\n")
b_ok = True
kk = np.linspace(0.0, 2 * np.pi, 721)
for t1 in [0.80, 1.00, 1.20, 1.50, 2.00, -1.00, -1.50, 0.70]:
    r = gbz_radius(t1, g)
    beta = r * np.exp(1j * kk)
    lhs = ((t1 + g / 2.0) + t2 / beta) * ((t1 - g / 2.0) + t2 * beta)       # 由 Eq.13 的 r
    disc0 = math.sqrt(abs(t1 ** 2 - g ** 2 / 4.0))
    rhs = (t1 ** 2 + t2 ** 2 - g ** 2 / 4.0
           + t2 * disc0 * (np.sign(t1 + g / 2.0) * np.exp(1j * kk)
                           + np.sign(t1 - g / 2.0) * np.exp(-1j * kk)))     # Y-W Eq.15
    dev = float(np.max(np.abs(lhs - rhs)))
    print(f"    t1={t1:6.2f}  r={r:.6f}  max| Eq.13代入 - Eq.15闭式 | = {dev:.3e}")
    b_ok &= dev < 1e-12
check("B1: Eq.13 的闭式半径 与 Eq.15 的闭式谱 严格自洽（两条独立推导路线）", b_ok)

print("\n  B1b| 二次方程根之积 == (t1-g/2)/(t1+g/2)（等价于 |b1*b2| = r^2）")
b_ok2 = True
for t1 in [0.80, 1.00, 1.20, 1.50, 2.00, -1.00, 0.70]:
    A = t2 * (t1 + g / 2.0)
    C = t2 * (t1 - g / 2.0)
    prod = abs(C / A) - gbz_radius(t1, g) ** 2
    print(f"    t1={t1:6.2f}  |C/A| - r^2 = {abs(prod):.3e}")
    b_ok2 &= abs(prod) < 1e-12
check("B1b: 根之积恒等式", b_ok2)

print("\n  B1c| 说明（不判对错）：朴素二次公式给出的 |b_i| 在**带边**（sin(theta)->0）偏差 ~sqrt(eps)。")
r = gbz_radius(1.20, g)
beta = r * np.exp(1j * kk)
E = np.sqrt(((1.20 + g / 2.0) + t2 / beta) * ((1.20 - g / 2.0) + t2 * beta))
A = t2 * (1.20 + g / 2.0); C = t2 * (1.20 - g / 2.0)
B = (1.20 ** 2 - g ** 2 / 4.0) + t2 ** 2 - E ** 2
dsc = np.sqrt(B ** 2 - 4 * A * C)
dev = np.maximum(np.abs(np.abs((-B + dsc) / (2 * A)) - r), np.abs(np.abs((-B - dsc) / (2 * A)) - r))
print(f"    t1=1.20: max 偏差 = {np.max(dev):.3e}（出现在 |sin theta| 最小处）")
print(f"    受限到 |sin theta|>1e-2 后：{np.max(dev[np.abs(np.sin(kk))>1e-2]):.3e}"
      "   ⇒ 偏差纯属判别式相消，非物理")
print("    ⇒ 实现层面必须用**根之积/根之和**或解析式，不能依赖 b=(-B±sqrt(B^2-4AC))/2A")

print("\n  B2| 诊断（**不判对错**）：拿 OBC 数值本征值反解，看哪些态落在 GBZ 上。")
print("      例外数随 r^-L 增长 ⇒ 这是陷阱 T1（强非正规矩阵本征值不可靠），不是物理。\n")
for t1 in [0.80, 1.00, 1.20, 1.50, 2.00, -1.00]:
    ev = np.linalg.eigvals(build_obc(L, t1, t2, g))
    r = gbz_radius(t1, g)
    A = t2 * (t1 + g / 2.0)
    B = (t1 ** 2 - g ** 2 / 4.0) + t2 ** 2 - ev ** 2
    C = t2 * (t1 - g / 2.0)
    disc = np.sqrt(B ** 2 - 4 * A * C)
    b1 = (-B + disc) / (2 * A)
    b2 = (-B - disc) / (2 * A)
    dev = np.maximum(np.abs(np.abs(b1) - r), np.abs(np.abs(b2) - r))
    n_exc = int(np.sum(dev >= 1e-8))
    n_edge = int(np.sum(np.abs(ev) < 1e-6))
    print(f"    t1={t1:6.2f} r={r:.6f} r^-L={r ** -L:.1e}  例外={n_exc:3d}  "
          f"其中|E|<1e-6的边缘态={n_edge}  例外态|E|最小值={np.min(np.abs(ev)):.2e}")

# ----------------------------------------------------------------------------
banner("C. 非布洛赫缠绕数四条路径互撞（t2=1, g=4/3）")
tc = t1_true(t2, g)
print(f"  理论上：拓扑非平庸区 |t1| < {tc:.6f}\n")
c_ok = True
for t1 in [0.2, 0.6, 1.0, 1.15, 1.19, 1.25, 1.5, 2.5]:
    Wn, wp, wm, r = W_numeric(t1, t2, g)
    Wp, wpp, wmp = W_polyroots(t1, t2, g)
    Wa = W_analytic(t1, t2, g)
    edge, m20, m120 = has_edge_mode(t1, t2, g)
    pred_edge = abs(t1) < tc
    print(f"    t1={t1:5.2f} r={r:.6f} | C1 W={Wn:+.6f} C2 W={Wp:+.6f} 解析 W={Wa:+.1f} | "
          f"C3 边缘态={edge} (预测={pred_edge}) min|E| {m20:.2e}->{m120:.2e}")
    c_ok &= (abs(Wn - Wa) < 1e-6) and (abs(Wp - Wa) < 1e-12) and (edge == pred_edge)
check("C: C1/C2/解析 三路一致，且 C3 边缘态出现区间与 W!=0 吻合", c_ok)

# ----------------------------------------------------------------------------
banner("D. 负对照：朴素 Bloch（积分圆取单位圆）")
d_ok = True
naive_pts = sorted([-t2 - g / 2, -t2 + g / 2, t2 - g / 2, t2 + g / 2])
for t1 in [0.2, 0.6, 1.0, 1.2, 1.5, 2.0]:
    wp = _wind_circle(lambda b: (t1 + g / 2.0) + t2 / b, 1.0)
    wm = _wind_circle(lambda b: (t1 - g / 2.0) + t2 * b, 1.0)
    Wb = -(wp - wm) / 2.0
    print(f"    t1={t1:5.2f}  朴素 Bloch W = {Wb:+.6f}   (真实非布洛赫 W = {W_analytic(t1,t2,g):+.1f})")
print(f"\n  朴素径跳变点（解析）= ±t2 ± g/2 = {[f'{x:+.6f}' for x in naive_pts]}")
print(f"  真实相变点 ±sqrt(t2^2+(g/2)^2) = ±{tc:.6f}")
check("D1: 朴素径跳变点与真实相变点无交集",
      all(abs(abs(x) - tc) > 1e-6 for x in naive_pts))
wp = _wind_circle(lambda b: (1.0 + g / 2.0) + t2 / b, 1.0)
wm = _wind_circle(lambda b: (1.0 - g / 2.0) + t2 * b, 1.0)
Wb1 = -(wp - wm) / 2.0
print(f"  朴素 Bloch 在 t1=1（拓扑相深处）取 W = {Wb1:+.6f}")
check("D2: 朴素 Bloch 在拓扑相深处**非整数**（体边对应彻底失效）",
      abs(Wb1 - round(Wb1)) > 1e-6)

# ----------------------------------------------------------------------------
banner("E. |t2| < g/2 分支：四个相变点（Y-W Eq.14）")
t2b, gb = 0.5, g
p1, p2 = t1_true(t2b, gb), t1_true2(t2b, gb)
print(f"  t2={t2b} < g/2={gb/2:.6f} ⇒ 预测相变点 ±{p1:.6f} 与 ±{p2:.6f}")
grid = np.arange(-1.5, 1.5001, 0.005)
Wg = np.array([W_analytic(x, t2b, gb) for x in grid])
jumps = [0.5 * (grid[i] + grid[i + 1]) for i in range(len(grid) - 1)
         if abs(Wg[i + 1] - Wg[i]) > 1e-9]
print(f"  数值跳变点 = {[f'{j:+.4f}' for j in jumps]}")
check("E1: 恰有四个跳变点", len(jumps) == 4, f"(实得 {len(jumps)})")
if len(jumps) == 4:
    pred = sorted([-p1, -p2, p2, p1])
    dev = max(abs(a - b) for a, b in zip(sorted(jumps), pred))
    check("E2: 四个跳变点 = ±sqrt(t2^2+(g/2)^2), ±sqrt((g/2)^2-t2^2)",
          dev < 3e-3, f"(最大偏差 {dev:.2e}，受 0.005 网格限制)")

# ----------------------------------------------------------------------------
banner("F. t3 != 0：GBZ 不再是圆（Y-W 补充材料 Eq.21-22）")
t3 = 0.2
print(f"  t2=1, g=4/3, t3={t3}。Y-W 报相变点 t1 ≈ ±1.56。")
print("  用「min|E| 随 L 指数衰减」判据（规避陷阱 T1）：\n")
Ls = [20, 40, 80]
print("    t1      " + "".join(f"L={L:<11d}" for L in Ls) + "判定")
f_ok = True
first_no = None
for t1 in [1.00, 1.20, 1.35, 1.45, 1.50, 1.55, 1.60, 1.70, 1.80, 2.00]:
    vals = [float(np.min(np.abs(np.linalg.eigvals(build_obc(L, t1, 1.0, g, t3))))) for L in Ls]
    ratio = vals[-1] / vals[0]
    edge = ratio < 0.20
    if not edge and first_no is None:
        first_no = t1
    print(f"    {t1:5.2f}   " + "".join(f"{v:<13.3e}" for v in vals)
          + ("有零模" if edge else "无零模"))
print(f"\n  边缘态消失的临界区间：{first_no - 0.05:.2f} ~ {first_no:.2f}（Y-W: ≈1.56）")
check("F1: 相变点落在 1.45~1.60（与 Y-W 的 1.56 一致）",
      1.45 <= first_no <= 1.60, f"(实得 {first_no:.2f})")

print("\n  附：E=0 处 |b2|=|b3| 判据的**退化**（本脚本踩过的坑，见 T3）")
rho = math.sqrt(t3 / 1.0)
s = rho + 1.0 / (t3 * rho)
tang = s * t3 - g / 2.0
print(f"    R- 的两根模恒为 sqrt(t3/t2)={rho:.6f}（与 t1,g 无关）")
print(f"    R+ 小模 = sqrt(t3/t2) 的『三点重合』处 t1 = {tang:.6f} ≠ 真实相变点")
check("F2: 该退化点 ≠ 真实相变点（故不能用它定相变）",
      abs(tang - first_no) > 0.05, f"(退化点 {tang:.4f} vs 相变 {first_no:.2f})")

# ----------------------------------------------------------------------------
banner("G. 规范约化自检（t3=0, |t1|>g/2）：S^-1 H S 谱 == 约化厄密谱")
g_ok = True
for t1 in [0.80, 1.00, 1.50, 2.00]:
    t1e = math.sqrt(t1 ** 2 - g ** 2 / 4.0)
    ev_nh = np.sort(np.linalg.eigvals(build_obc(20, t1, t2, g)).real)
    ev_h = np.sort(np.linalg.eigvalsh(build_herm_reduced(20, t1e, t2)))
    dev = float(np.max(np.abs(ev_nh - ev_h)))
    print(f"    t1={t1:5.2f}  t1_eff={t1e:.9f}  max|Re E_NH - E_herm| = {dev:.3e}")
    g_ok &= dev < 1e-8
check("G: 谱逐能级一致（L=20，避开强非正规的数值噪声）", g_ok)

# ----------------------------------------------------------------------------
banner("H. 对撞 Kawabata-Shiozaki-Ueda-Sato, PRX 9, 041015 (2019)（arXiv:1812.09133）")
print("  该文 Eq.(50)-(55) 与附录 I 处理的**就是本模型**，字典：v=t1, g=gamma/2, w=t2。")
print("  注意其 gamma_{ours} = 2g_{theirs}，脚本里 g 变量 = gamma_{ours} = 2*g_{theirs}。\n")

print("  H1| Eq.(52) 的 Z 缠绕数：W = ∮ dk/(4πi) tr[ S H^-1 dH/dk ]，S = sigma_z")
print("      在 GBZ 圆 beta = r*e^{iq} 上直接数值积分（第四条独立路径）\n")


def W_eq52(t1, t2, g, N=262144):
    """PRX 9, 041015 Eq.(52)，用我们记号：v=t1, w=t2, 其 g = 我们 gamma/2。
    对 H(beta) = [[0, (v+g)+w/beta],[(v-g)+w*beta, 0]] 做相位积分。"""
    v, w, gs = t1, t2, g / 2.0
    r = math.sqrt(abs((v - gs) / (v + gs)))
    q = np.linspace(0.0, 2.0 * np.pi, N, endpoint=True)
    beta = r * np.exp(1j * q)
    Rp = (v + gs) + w / beta
    Rm = (v - gs) + w * beta
    integrand = w * beta / Rm + (w / beta) / Rp
    return float(np.real(np.trapezoid(integrand, q)) / (4.0 * np.pi))


h_ok = True
for t1 in [0.2, 0.6, 1.0, 1.15, 1.19, 1.25, 1.5, 2.5]:
    Weq = W_eq52(t1, t2, g)
    Wa = W_analytic(t1, t2, g)
    print(f"    t1={t1:5.2f}   Eq.(52) 积分 W = {Weq:+.9f}   闭式 W = {Wa:+.1f}")
    h_ok &= abs(Weq - Wa) < 1e-8
check("H1: 教科书式 Eq.(52) 的 Z 缠绕数 == 我们的闭式（第四条独立路径）", h_ok)

print("\n  H2| SLS vs CS —— 非厄密下二者**不再等价**（该文 §II A 的核心）")
print("      SLS：  sigma_z H    sigma_z^-1 = -H      （该文 Eq.(3)(20)(51)）")
print("      CS ：  sigma_z H^dag sigma_z^-1 = -H      （该文 Eq.(4)，= TRS·PHS）\n")
h2_ok = True
for t1 in [1.0, 1.5]:
    for gg in [0.0, g]:
        H = build_obc(20, t1, t2, gg)
        Sz = np.diag(np.tile([1.0, -1.0], 20))
        sls = float(np.max(np.abs(Sz @ H @ Sz + H)))
        cs = float(np.max(np.abs(Sz @ H.conj().T @ Sz + H)))
        tag = "厄密极限" if gg == 0 else "非厄米"
        print(f"    t1={t1:4.1f} g={gg:.4f} ({tag})   |SLS 残差|={sls:.3e}   |CS 残差|={cs:.3e}")
        h2_ok &= sls < 1e-12
        if gg == 0.0:
            h2_ok &= cs < 1e-12          # 厄密极限下二者等价
        else:
            h2_ok &= cs > 1e-3           # 非厄米下 CS **不成立**
check("H2: 模型满足 SLS；CS 只在 gamma=0 时成立 ⇒ 非厄密下必须叫 SLS，不是手征对称", h2_ok)

print("\n  H3| 附录 I 的精确解：E(q) = ±sqrt(v²+w²-g² + 2*sqrt(v²-g²) w cos q)  (Eq.(I9))")
print("      并核对其边界条件 A_{L+1} = B_0 = 0 (Eq.(I3)) 与我们的 OBC 构造一致\n")
h3_ok = True
for t1 in [0.8, 1.0, 1.5]:
    v, w, gs = t1, t2, g / 2.0
    disc = math.sqrt(v ** 2 - gs ** 2)
    q = np.linspace(0.0, 2.0 * np.pi, 4001)
    band = np.sqrt(np.maximum(v ** 2 + w ** 2 - gs ** 2 + 2 * disc * w * np.cos(q), 0.0))
    hi_band = float(np.max(band))
    # 比较用**良态**路径：约化厄密模型的 eigvalsh（eigvalsh 无 T1 问题）
    # 有限链带顶 < 无穷链带顶，修正 ~ 1/L² ⇒ 用 L=60 与 L=480 做标度检查
    t1e = math.sqrt(v ** 2 - gs ** 2)
    d60 = float(np.max(np.abs(np.linalg.eigvalsh(build_herm_reduced(60, t1e, w))))) - hi_band
    d480 = float(np.max(np.abs(np.linalg.eigvalsh(build_herm_reduced(480, t1e, w))))) - hi_band
    topo_pred = w > disc
    edge_obs, _, _ = has_edge_mode(t1, t2, g)
    print(f"    t1={t1:4.2f} sqrt(v²-g²)={disc:.6f} 带顶(I9)={hi_band:.9f}  "
          f"dev(L=60)={d60:+.3e}  dev(L=480)={d480:+.3e}  ratio={d480/d60:.4f} (1/L² 预测 "
          f"{(60/480)**2:.4f})  预测拓扑={topo_pred} 实测边缘态={edge_obs}")
    h3_ok &= abs(d480) < 5e-5 and abs(d480 / d60) < 0.02   # 修正按 ~1/L² 收敛到 0
    h3_ok &= (edge_obs == topo_pred)                        # 拓扑判据 w > sqrt(v²-g²)
check("H3: 附录 I 的闭式色散（有限尺寸按 1/L² 收敛）与拓扑判据 w>sqrt(v²-g²) 均一致", h3_ok)

# ----------------------------------------------------------------------------
banner("汇总")
if _issues:
    print(f"未通过 {len(_issues)} 项：")
    for x in _issues:
        print("   -", x)
    sys.exit(1)
print("全部检查通过。")
sys.exit(0)
