#!/usr/bin/env python3
"""
qkm_u2_slice.py — 3 量子原生栏：U=2 主切片 + U=0 参照切片（并行 + 可选 warm-start）
============================================================================
定位：qkm_grid_features.py 的"切片化 + 并行化"运行入口，产出 qkm_ml.py 直接
可用的 npz。不做任何新物理，只把原有全网格流程（逐点 DQAP-VQE）收敛到**少量
U 层**上跑，并顺手补一个精确参照核 K_ED。

与 qkm_grid_features.py 的关系：
    原有全网格版逐点**串行**（qkm_grid_features.py:159 的 for 循环，实测
    ~82 min/点，M=3, maxiter=2000）。本脚本 = 同一套原语 + 六个增量：
        A) --u-list 显式选 U 层（U=2 主 + U=0 参照 -> 不用跑满 7 层 linspace(0,4)）
        B) --workers 并行：按 (U, t1) 分行，行内串行、行间 ProcessPool 并行
        C) --warm-start 行内 t2 链式热启动（x0 = 前一格点收敛参数；
           跨 t1=t2 对角线后 Q 是否塌 = --micro 微基准要回答的问题）
        D) K_ED：逐点存 ED GS 流形 -> 流形间 fidelity 参照核（精确、~免费）
        E) 逐点隔离 + 收敛诊断：单点异常不再炸掉整个 pool（旧版一个
           ArpackNoConvergence 就让 pool 退出时 drain 完所有已提交行才报错）；
           success/nfev/nit/message 随结果落盘（旧版只留 res.fun -> "跑完了
           但没收敛"与"跑得挺好"在输出里长得一模一样）
        F) --resume 断行续跑：逐行原子落盘 VQE **参数**（~2KB/行，不存态），
           重跑时跳过已完成的行；ψ 由 x 重建（~2s/点 vs VQE ~2494s/点）

依赖标注（哪些调原有代码/环境，改动前请先读对应文件）：
    ── 原有代码 ──────────────────────────────────────────────────
    dqap_ssh_hubbard.py            build_ssh_hubbard_hamiltonian /
                                   build_dqap_circuit_spinful / run_vqe（x0 热启动）
    dqap_ssh_hubbard_tbc_berry.py  sector_gs / N_TARGET / DEGEN_TOL（ED N=8 扇区）
    qkm_grid_features.py           load_grid / kernel_matrix（仅复用，不修改）
    （本脚本**不碰** baseline_ml.py / kernel_ml_utils.py —— ① 的 feature 冻结期）
    ── 原有数据文件 ───────────────────────────────────────────────
    ../topo_dataset_full.npz       t1_vals/t2_vals/U_vals/label
                                   （唯一规格来源，轴直接读自它 -> 口径零漂移）
    ── 环境 ──────────────────────────────────────────────────────
    numpy / qiskit.quantum_info.Statevector / scipy（optimize，经 run_vqe）
    concurrent.futures.ProcessPoolExecutor（统一 mp_context='spawn'：Windows 原本
    即 spawn；Linux 上规避 fork-after-qiskit 死锁 -> 必须 __main__ 保护；
    重模块 qiskit 在每 worker 里重新 import，属预期开销）

用法：
    # A0 微基准（先跑这个定样本量。3 次 VQE 父进程串行，~2.25h 墙钟）
    python qkm_u2_slice.py --micro --workers 8

    # U=2 主 + U=0 参照切片（A0 定 max-pts 后；warm-start 待 A0 判定）
    python qkm_u2_slice.py --u-list 3,0 --max-pts 156 --workers 8
    python qkm_u2_slice.py --u-list 3,0 --max-pts 156 --workers 8 --warm-start --save-ed

    # 断点续跑（崩了/被杀之后，原地重跑同一条命令再加 --resume 即可）
    python qkm_u2_slice.py --u-list 3,0 --workers 8 --warm-start --resume

    # 全网格（等于旧版行为，仅保底；实际应切片）
    python qkm_u2_slice.py --workers 8

输出：qkm_grid_M{M}.npz（默认路径 = qkm_ml.py 的默认读取路径，drop-in 兼容）
    = 原有 key（t1_vals/t2_vals/U_vals, idx, t1/t2/U/lab, K_DQAP, params,
                 E, E_ed, Q, M, maxiter, boundary, n_target, n_triv, n_topo）
    + K_ED      (n,n)  ED GS 流形 fidelity 核（精确参照，与 K_DQAP 同点同规）
    + ed_dims   (n,)   每点 ED GS 简并度（流形投影维度）
    + svs       (n, 2^(4L)) 复数 ψ_DQAP，~1MB/点（n=312 时 ~312MB）。与
                ed_states 一起让**本文件自成一体**：K_DQAP 可复算、可换核复分析，
                不必回头去 .stage2 找态
    + vqe_success/vqe_nfev/vqe_nit/vqe_dt/vqe_message  (n,) 每点 VQE 收敛诊断 + 墙钟
    + engine    ()  'qiskit'|'sector'——本次跑用的能量求值引擎（溯源用）
    + 失败点已**成对剔除**（idx 与所有逐点数组一起筛，见 main 注释）
    --save-ed 时另存 ed_states (n, dmax, 2^(4L)) 复数流形，行态（与 Veds 同口径）。
                尺寸 = dmax × 1MB/点（不是 1MB/点；dmax = ed_dims.max()，可到 8），谨慎
    --ckpt-dir 下逐行存 VQE 参数断点（默认 <M 网格名去掉 .npz>_rows/，~2KB/行，
                跑完可删；--resume 就靠它）
    --micro 时另出 qkm_a0_bench.npz（计时/Q/nit 表）
    .stage2 文件：<M 网格名>.npz.stage2.npz（[2/4] 段结束的快照，可直接
                读回重算 [3/4]/[4/4]；由 --resume 的断点目录可完全重建）
"""

import argparse
import multiprocessing
import os
import sys
import time
import traceback

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

import numpy as np
from concurrent.futures import ProcessPoolExecutor
from qiskit.quantum_info import Statevector

_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.dirname(_HERE)
for p in (_HERE, _DATA):
    if p not in sys.path:
        sys.path.insert(0, p)

# ── 原有代码：DQAP 线路 / VQE 主循环 / ED N=8 扇区 ─────────────────────
from dqap_ssh_hubbard import (
    build_ssh_hubbard_hamiltonian,
    build_dqap_circuit_spinful,
    run_vqe,
)
from dqap_ssh_hubbard_tbc_berry import sector_gs, N_TARGET, DEGEN_TOL

# ── 原有代码：网格轴读取 + 单态 fidelity kernel（K_DQAP 复用）──────────
from qkm_grid_features import load_grid, kernel_matrix

L = 4
BOUNDARY = 'APBC'          # 与 pilot / 标签计算口径一致（勿改）
OUT_TMPL = os.path.join(_HERE, 'qkm_grid_M{M}.npz')
MICRO_OUT = os.path.join(_HERE, 'qkm_a0_bench.npz')


# ════════════════════════════════════════════════════════════════════════
# 切片选择
# ════════════════════════════════════════════════════════════════════════
def select_slice(t1, t2, U, label, u_idxs, max_pts=None):
    """C 序展平后取 U 层 ∈ u_idxs 且 label∈{0,1} 的点（剔除临界 2 / 未定 3，
    同 baseline_ml mask 口径）。返回 (idx, t1p, t2p, Up, lab)，idx 为全网格
    扁平索引 —— 与 qkm_ml.py 的 load_and_align 对齐口径完全一致。"""
    n1, n2, nu = len(t1), len(t2), len(U)
    u_idxs = sorted(u_idxs)                 # 升序 -> idx 单调递增（与旧版同口径）
    idx_all = [i * n2 * nu + j * nu + k
               for i in range(n1) for j in range(n2)
               for k in u_idxs
               if 0 <= k < nu and label[i, j, k] in (0, 1)]
    if max_pts:
        rng = np.random.default_rng(42)      # 确定性子集（与旧 select_binary 同种子）
        pick = rng.choice(len(idx_all), size=max_pts, replace=False)
        pick.sort()
        idx_all = [idx_all[i] for i in pick]
    idx = np.array(idx_all, dtype=np.int64)
    t1p = np.array([t1[i // (n2 * nu)] for i in idx])
    t2p = np.array([t2[(i // nu) % n2] for i in idx])
    Up = np.array([U[i % nu] for i in idx])
    lab = np.array([int(label[i // (n2 * nu), (i // nu) % n2, i % nu])
                    for i in idx], dtype=np.int8)
    return idx, t1p, t2p, Up, lab


# ════════════════════════════════════════════════════════════════════════
# 并行 worker（顶层函数，Windows spawn 可 pickle；全在 qiskit/scipy 环境内）
# ════════════════════════════════════════════════════════════════════════
# 一条记录的"失败"缺省值：所有 key 都在，成功时被覆盖。用 dict 而不是裸
# tuple，是因为要带的诊断字段（success/nfev/nit/message/dt）越加越多，而 tuple
# 一旦改长度，_row_worker / run_slice / micro_bench 三处解包会**静默错位**。
_PT_FAIL = dict(ok=False, err='', flat=-1, x=None, sv=None,
                E=float('nan'), Q=float('nan'), E_ed=float('nan'), V=None,
                success=False, nfev=-1, nit=-1, message='', dt=float('nan'),
                dt_rebuild=float('nan'), cap=0.0)


def _vqe_guard(cap):
    """单点 VQE 墙钟上限 -> (callback 或 None, state)。cap<=0/None = 关闭，
    返回 (None, state)，VQE 调用与旧版逐字节等价（scipy 的 _wrap_callback 对
    callback=None 直接原样返回，minimize 路径无变化）。

    为什么用 StopIteration 而不是抛自定义异常：scipy 的
    _call_callback_maybe_halt 专门接这个异常，把它翻译成"优化器干净停下"
    （task 置 505），**不**让它抛穿 minimize。实测（_timeout_probe.py，
    scipy 1.18.0）：命中 cap 时 minimize 正常返回，success=False、
    message='`callback` raised `StopIteration`.'，而 x/fun = 最后一次迭代的
    值 —— 部分优化结果仍可用。这比抛异常强：抛异常就没 x，这点连"部分解"
    都留不下，resume 时只能重烧一个 cap。

    **版本闸门（2026-09-15 服务器烟测实证）**：_call_callback_maybe_halt 是
    scipy>=1.11 才有的内部函数。服务器 Python 3.8 的 scipy 天花板是 1.10.1
    -> 没有这个吸收器，StopIteration 直接**穿出** minimize，落到 _point_single
    的 except 里被记成裸 'StopIteration:'（空消息）。两处连带损伤：部分解
    x/fun 全丢；err 前缀不是 'Timeout:'，_replay_prev 认不出来 -> resume 会
    对每个超时点重烧一整个 cap。所以**不能依赖 scipy 吸收**：state 里留一份
    最后一次 xk，由调用方 try/except 自己接（见 _point_single / _PartialVQE）。

    止损粒度：L-BFGS-B 每完成一次迭代回调一次，一次迭代 ≈ 15-20 次 f 求值
    × ~1.7 s ≈ 25-34 s（probe 实测 20 nfev/迭代）。所以实际止损点是
    cap + 最多一次迭代，不是精确的 cap。"""
    state = {'hit': False, 't0': time.perf_counter(),
             'xk': None, 'nit': 0}
    if not cap or cap <= 0:
        return None, state

    def _cb(xk):                    # L-BFGS-B 以 callback(xk) 调用
        # 每次迭代留一份 xk：老 scipy 不吸收 StopIteration 时（见上），
        # 这是唯一能把"最后一次迭代参数"捞回来的地方。
        state['xk'] = np.array(xk, dtype=float, copy=True)
        state['nit'] += 1
        if time.perf_counter() - state['t0'] > cap:
            state['hit'] = True
            raise StopIteration
    return _cb, state


class _PartialVQE:
    """老 scipy 下 StopIteration 穿出 minimize 时，顶替 scipy 的 OptimizeResult。
    字段名/用法逐一对齐（x/fun/success/nfev/nit/message），好让 _point_single
    后续代码一行都不用改。fun 置 nan 作哨兵：随后用同一个 psi 现算
    <psi|H|psi>（见 _point_single），比再建一次线路便宜且数值同源。"""

    def __init__(self, x, nit, cap):
        self.x = np.asarray(x, dtype=float)
        self.fun = float('nan')
        self.success = False          # 撞上限 = 没收敛，与新版 scipy 同语义
        self.nfev = -1                # 老 scipy 不留计数；-1 = 未知（同 _PT_FAIL）
        self.nit = int(nit)
        self.message = (f'`callback` raised `StopIteration` '
                        f'(cap={cap:.0f}s, scipy<1.11 无吸收器)')


def _point_single(v, w, uu, M, maxiter, seed, x0=None, cap=None,
                  engine='qiskit'):
    """单点：ED N=8 流形（Q 参照 + K_ED 素材）-> DQAP-VQE -> ψ_VQE + 品质 Q。
    全为对原有代码的调用（见文件头依赖标注）。返回**记录 dict**（见 _PT_FAIL）。

    为什么带 try/except：sector_gs 里的 eigsh 会抛 ArpackNoConvergence，
    L-BFGS-B 遇到 NaN/inf 起手会抛 ValueError。旧版这两种异常都会直接穿出
    worker -> pool.map 抛出 -> 执行器 __exit__ 又 shutdown(wait=True)，
    于是**已提交但没跑的行会全部跑完**才把 traceback 交回父进程（A0 实测：
    任务 #1 就失败，报错却在 6 个任务全跑完之后才出现）。单点隔离后一行内
    坏一点只丢那一点，其余照跑、照落盘。

    注意 success=False 与异常是两回事：scipy 的 minimize 不收敛是**返回**
    success=False，不抛。旧版把 success/nfev/nit/message 全丢了，只留
    res.fun，于是"跑到 maxiter 上限"和"收敛得很好"在输出里无法区分。

    cap>0 时给 VQE 加墙钟上限（见 _vqe_guard）。超时**不是**异常：部分解照样
    走完 ψ 重建、字段齐全，但 ok=False（没收敛）-> 会被失败筛成对剔除，不会
    静默混进 Q/K_DQAP 统计。"""
    rec = dict(_PT_FAIL)
    rec['cap'] = float(cap) if (cap and cap > 0) else 0.0
    t0 = time.perf_counter()
    try:
        h = build_ssh_hubbard_hamiltonian(L, v, w, uu, BOUNDARY)      # 原有代码
        Mh = h.to_matrix(sparse=True).tocsr()
        E0_ed, _, vecs_ed, _ = sector_gs(Mh, N=N_TARGET, tol=DEGEN_TOL)  # 原有代码
        objective = None
        if engine == 'sector':
            # 扇区压缩引擎（2026-09-22）：电路严格活在 (N_up,N_dn)=(L,L) 扇区
            # （逐门守恒，4900/65536 维，无损）。A/B 23/23 PASS：能量与 Qiskit
            # 路径差 ~6e-13、全态 overlap 1-4e-14、VQE 轨迹复现、本地 1310x。
            # 推导与纪律见 sector_engine.py 头注。lazy import：默认 qiskit
            # 路径零新增依赖面。
            from sector_engine import SectorEngine
            objective = SectorEngine(L, BOUNDARY, v, w, uu, Mh).energy
        if x0 is not None:                    # run_vqe 内部也会验 3M 尺寸，这里
            x0 = np.asarray(x0, dtype=float).reshape(-1)  # 先兜底，错尺寸当无热启动
            if x0.size != 3 * M or not np.all(np.isfinite(x0)):
                x0 = None                     # 带 NaN/inf 的 x0 会被 L-BFGS-B 拒
        cb, gst = _vqe_guard(cap)             # 计时从这里起（只管 VQE 段）
        try:
            res = run_vqe(L, v, w, uu, BOUNDARY, M, h,   # 原有代码（x0=热启动）
                          maxiter=maxiter, verbose=False, seed=seed, x0=x0,
                          callback=cb, objective=objective)
        except StopIteration:
            # scipy<1.11（Python 3.8 的天花板）不吸收 callback 抛的
            # StopIteration -> 自己接，造一个等价的部分解（详见 _vqe_guard）。
            # gst['hit'] 为假 = 外来 StopIteration（本文件唯一的 raise 是我们
            # 自己的 cap），照旧抛穿，不替别人擦屁股。
            if not gst['hit'] or gst['xk'] is None:
                raise
            res = _PartialVQE(gst['xk'], gst['nit'], cap)
        x = np.asarray(res.x, dtype=float)
        qc = build_dqap_circuit_spinful(L, x, v, w, uu, BOUNDARY)     # 原有代码
        sv = np.asarray(Statevector(qc).data, dtype=complex)          # qiskit 环境
        ov = vecs_ed @ sv.conj()                  # 向 ED GS 流形投影
        # 老 scipy 的部分解没有 res.fun（见 _PartialVQE）：用同一个 psi 现算
        # <psi|H|psi>，与 compute_energy 的定义同源（sv.expectation_value(h).real）。
        E_vqe = (float(res.fun) if np.isfinite(res.fun)
                 else float(np.real(np.vdot(sv, Mh @ sv))))
        # scipy 对 StopIteration 给的 message 是 "`callback` raised
        # `StopIteration`." —— 对读者是黑话（那只是我们实现超时的手段）。
        # 换成自解释的前缀，好让 [2b/4] 的 message 直方图一眼能读。
        msg = str(getattr(res, 'message', ''))
        rec.update(ok=not gst['hit'], x=x, sv=sv, E=E_vqe,
                   Q=float((np.abs(ov) ** 2).sum()), E_ed=float(E0_ed),
                   V=np.asarray(vecs_ed, dtype=complex),
                   success=bool(res.success) and not gst['hit'],
                   nfev=int(res.nfev),
                   nit=int(getattr(res, 'nit', -1)),
                   message=(f'[timeout cap={rec["cap"]:.0f}s] ' + msg
                            if gst['hit'] else msg))
        if gst['hit']:
            # err 前缀 'Timeout:' 是**判据**（见 _replay_prev）：断点里靠它
            # 区分"超时的部分解"和"真异常"，好让 resume 不重烧一个 cap。
            rec['err'] = (f'Timeout: VQE 超过 {rec["cap"]:.0f}s 上限，停在 '
                          f'nit={rec["nit"]} nfev={rec["nfev"]}（未收敛）')
    except Exception as exc:                  # 单点失败不拖垮整行（见 docstring）
        # 只留 type+str 会让裸 StopIteration（str 为空）这类异常无从下手
        # —— 2026-09-15 服务器烟测就是被这个坑住的。只留最后一帧的
        # "File ..., line N, in func"：足够定位，又不会把 12MB 的 sv/V 塞进
        # err。**不能**取 tb[-2]：Python 3.11+ 的 traceback 末尾是
        # "    ^^^^^" 脱字符行 + 异常行，tb[-2] 抓到的是脱字符（实测）。
        tb = traceback.format_exc().strip().splitlines()
        fr = next((ln.strip() for ln in reversed(tb)
                   if ln.lstrip().startswith('File "')), '?')
        rec['err'] = f'{type(exc).__name__}: {exc} @ {fr}'
    rec['dt'] = time.perf_counter() - t0
    return rec


def _rebuild_from_x(x, v, w, uu):
    """resume 路径：由 VQE 参数 x 重建 ψ / ED 流形 / Q（全部确定性）。
    ED 反正要重算（K_ED 素材），所以这里一次性把 E_ed、V、Q 都补齐 ——
    断点文件里因此**不需要**存 sv/V，从 ~12MB/行 降到 ~2KB/行。"""
    h = build_ssh_hubbard_hamiltonian(L, v, w, uu, BOUNDARY)
    Mh = h.to_matrix(sparse=True).tocsr()
    E0_ed, _, vecs_ed, _ = sector_gs(Mh, N=N_TARGET, tol=DEGEN_TOL)
    qc = build_dqap_circuit_spinful(L, np.asarray(x, float), v, w, uu, BOUNDARY)
    sv = np.asarray(Statevector(qc).data, dtype=complex)
    Q = float((np.abs(vecs_ed @ sv.conj()) ** 2).sum())
    return sv, float(E0_ed), Q, np.asarray(vecs_ed, dtype=complex)


def _replay_prev(prev, cap):
    """该断点本次是"只重建 ψ、不跑 VQE"（True）还是"重算"（False）。

    ok 点：重建（已收敛，重算纯浪费）。
    超时点：err 以 'Timeout:' 开头、且本次 cap 不比当初大 -> 也重建，沿用
      上次的部分解。同样的确定性计算配同样的预算只会**再次**超时，重算纯粹
      白烧一个 cap；想重啃就调大 --point-timeout（cap 变大 = 换预算重试）。
    其余（异常点 / 断点里没留下有限 x / cap 调大）：重算。

    判定键故意用 err 前缀而不是另设一个 bool 字段：err 是断点里逐点保真、
    且在人会看的每一处（失败清单）都会打出来的字符串。让"代码判据"和"人看到
    的字"是同一个东西，就不会出现"日志说超时、代码当异常重算"这种两边不一致
    —— 那正是本次审计一直在抓的"打印的数 ≠ 实际"。cap 另存，因为重试判据要
    比大小。"""
    if prev is None or prev['x'] is None:
        return False
    if prev['ok']:
        return True
    if not str(prev['err']).startswith('Timeout:'):
        return False
    old = float(prev['cap'])
    if not np.isfinite(old) or old <= 0:
        return False
    new = float(cap) if (cap and cap > 0) else float('inf')
    return new <= old


def _row_worker(args):
    """一行 (U,t1) 的点：C 序内已按 t2 升序（idx 中 j 在中位），链式跑。
    warm=True 时 x0 = 前一格点收敛参数（参数延拓）；False 时全部随机起。
    done={flat: rec} 是 --resume 命中的断点：命中的点**不重跑 VQE**，只用其中
    的 x 重建 ψ/ED/Q（~2s/点 vs VQE ~2494s/点）。命中判据 = _replay_prev
    （ok 点 + cap 未调大的超时点）。重建点同样参与热启动链。
    cap>0 时每点 VQE 带墙钟上限（见 _vqe_guard / _point_single）。
    返回 ((u_idx, t1_idx), [记录 dict, ...])。"""
    (u_idx, t1_idx), pts, M, maxiter, seed, warm, done, cap, engine = args
    out = []
    x0 = None
    for fl, v, w, uu, _lab in pts:
        fl = int(fl)
        v, w, uu = float(v), float(w), float(uu)
        prev = done.get(fl)
        if _replay_prev(prev, cap):
            rec = dict(prev, flat=fl)
            t0 = time.perf_counter()
            try:
                sv, e0, q, v_ed = _rebuild_from_x(prev['x'], v, w, uu)
                rec.update(sv=sv, E_ed=e0, Q=q, V=v_ed)
                if abs(q - prev['Q']) > 1e-6:
                    # 断点里的 Q 与现在代码算出的不一致 -> 代码或环境变过，
                    # 该断点的可信度存疑（不致命，但必须让人看见）
                    rec['message'] = (f'[resume Q 漂移 {q - prev["Q"]:+.2e}] '
                                      + rec['message'])[:200]
            except Exception as exc:
                rec = dict(prev, flat=fl, ok=False,
                           err=f'rebuild: {type(exc).__name__}: {exc}')
            # 注意：**不**覆盖 rec['dt'] —— dt 的语义是"这一点跑 VQE 花了多久"，
            # 是跨 resume 保留的历史成本；本次只花的重建时间另记 dt_rebuild。
            # 若在这里覆盖，resume 之后 vqe_dt 会变成重建时间（~2s），
            # 输出的"每点 VQE 成本"就静默变成假数。
            rec['dt_rebuild'] = time.perf_counter() - t0
        else:
            rec = _point_single(v, w, uu, M, maxiter, seed + fl, x0, cap=cap,
                                engine=engine)
            rec['flat'] = fl
        out.append(rec)
        # 链完整性：只有**成功且有限**的 x 才允许往下传。scipy 在
        # ABNORMAL_TERMINATION_IN_LNSRCH 等情况下给出的 res.x 可能是 NaN/inf，
        # 旧版无条件 x0 = x，会把垃圾顺整条 t2 行传下去；而唯一的护栏只查
        # 尺寸（3M 不变）-> 整行静默污染，且因为 success 被丢弃，看不出来。
        if warm and rec['ok'] and np.all(np.isfinite(rec['x'])):
            x0 = rec['x']
    return (u_idx, t1_idx), out


def _row_ckpt_path(ckpt_dir, key):
    u_idx, t1_idx = key
    return os.path.join(ckpt_dir, f'row_u{u_idx:02d}_t1{t1_idx:02d}.npz')


def _save_row_ckpt(ckpt_dir, key, recs, M):
    """原子落盘一行。只存 VQE **参数** x 与诊断，不存 sv/V —— VQE 是唯一昂贵段
    （A0 实测 ~2494 s/点），而由 x 重建 ψ 只要 ~2 s，ED 更便宜。存态会让断点从
    ~2KB/行 涨到 ~12MB/行（n=312 时 ~300MB），换来的只是 resume 时省 ~10 分钟。

    原子性：np.savez 直接写目标路径，若中途被杀会留下半截文件，而 --resume 只看
    文件存不存在 -> 会把半截当有效断点。故先写 .tmp 再 os.replace（同盘原子）。"""
    path = _row_ckpt_path(ckpt_dir, key)
    n = len(recs)
    x = np.full((n, 3 * M), np.nan)
    for i, r in enumerate(recs):
        # 存"有限 x"而不是"ok 的 x"：超时点 ok=False，但它的 x 是最后一次迭代
        # 的部分解 —— resume 时靠它重建 ψ（见 _replay_prev），丢了就只能重烧一
        # 个 cap。NaN/inf 仍不存：L-BFGS-B 在 ABNORMAL_TERMINATION 下会给出
        # 垃圾 x，存进去会被下游当有效参数。
        if r['x'] is not None and np.all(np.isfinite(r['x'])):
            x[i] = r['x']
    tmp = path[:-4] + '.tmp'          # 去掉 .npz；np.savez 自己会补回 .npz
    np.savez(tmp,
             flat=np.array([r['flat'] for r in recs], dtype=np.int64),
             ok=np.array([bool(r['ok']) for r in recs]),
             err=np.array([r['err'] for r in recs], dtype='U200'),
             x=x,
             E=np.array([r['E'] for r in recs]),
             Q=np.array([r['Q'] for r in recs]),
             E_ed=np.array([r['E_ed'] for r in recs]),
             dt=np.array([r['dt'] for r in recs]),
             dt_rebuild=np.array([r['dt_rebuild'] for r in recs]),
             cap=np.array([r['cap'] for r in recs]),
             success=np.array([bool(r['success']) for r in recs]),
             nfev=np.array([r['nfev'] for r in recs], dtype=np.int64),
             nit=np.array([r['nit'] for r in recs], dtype=np.int64),
             message=np.array([r['message'] for r in recs], dtype='U200'))
    os.replace(tmp + '.npz', path)


def _load_row_ckpt(path):
    """读回一行断点 -> [记录 dict]。只恢复参数与诊断，sv/V/Q 由
    _rebuild_from_x 在 worker 里重算（所以这里 Q 先照抄，worker 会覆盖并
    与它比对，用来发现"断点写于旧代码"）。"""
    z = np.load(path)
    has_reb = 'dt_rebuild' in z.files          # 老断点没有这个字段，容忍
    has_cap = 'cap' in z.files                 # 同上（cap 是 2026-09-15 加的）
    recs = []
    for i in range(len(z['flat'])):
        xi = np.array(z['x'][i], dtype=float)
        recs.append(dict(_PT_FAIL,
                         flat=int(z['flat'][i]), ok=bool(z['ok'][i]),
                         err=str(z['err'][i]),
                         # 不再按 ok 取 x：超时点 ok=False 却留着部分解（见
                         # _save_row_ckpt）。真坏点存的还是 NaN -> 回 None。
                         x=(xi if np.all(np.isfinite(xi)) else None),
                         E=float(z['E'][i]), Q=float(z['Q'][i]),
                         E_ed=float(z['E_ed'][i]), dt=float(z['dt'][i]),
                         dt_rebuild=(float(z['dt_rebuild'][i]) if has_reb
                                     else float('nan')),
                         cap=(float(z['cap'][i]) if has_cap else 0.0),
                         success=bool(z['success'][i]),
                         nfev=int(z['nfev'][i]), nit=int(z['nit'][i]),
                         message=str(z['message'][i])))
    return recs


def run_slice(idx, t1p, t2p, Up, lab, M, maxiter, seed, workers, warm,
              n2, nu, verbose=True, ckpt_dir=None, resume=False, cap=None,
              engine='qiskit'):
    """按 (U,t1) 分行 -> ProcessPool 并行；结果按原 idx 顺序重组（与
    qkm_grid_features 输出顺序一致）。n2/nu 是网格尺寸（扁平索引反推
    (i,j,k) 用），由 main 传入。
    ckpt_dir 非空 -> 每行算完即原子落盘；resume=True -> 已命中的行不重跑
    VQE（命中判据 = _replay_prev；点集不匹配 / 文件损坏的行自动重算并告警）。
    cap>0 -> 每点 VQE 带墙钟上限。返回 [记录 dict, ...]。"""
    i_of = lambda fl: fl // (n2 * nu)
    rows = {}
    for fl, v, w, uu, lb in zip(idx, t1p, t2p, Up, lab):
        i = i_of(int(fl))
        k = int(fl) % nu
        rows.setdefault((i, k), []).append((int(fl), v, w, uu, int(lb)))

    ckpt = {}
    n_replay = 0        # 真会跳过 VQE 的点（ok + cap 未调大的超时）
    n_carry = 0         # 其中属于"超时部分解沿用"的
    n_dead = 0          # 断点不可用、照常重算的
    if ckpt_dir and resume:
        for key, pts in rows.items():
            path = _row_ckpt_path(ckpt_dir, key)
            if not os.path.exists(path):
                continue
            try:
                recs = _load_row_ckpt(path)
            except Exception as exc:
                print(f'[warn] 断点 {os.path.basename(path)} 读不了'
                      f'（{type(exc).__name__}: {exc}），该行重算')
                continue
            want = {int(p[0]) for p in pts}
            if not want <= {r['flat'] for r in recs}:
                print(f'[warn] 断点 {os.path.basename(path)} 点集不匹配'
                      f'（网格或 --max-pts 变了？），该行重算')
                continue
            by_flat = {r['flat']: r for r in recs}
            ckpt[key] = by_flat
            # 用 _replay_prev（worker 里的**同一个**判据）来数，不在这里另写
            # 一遍口径：两处一旦分叉，"打印的跳过数"就又和实际不符 —— 正是
            # 本次审计盯的"打印的数 ≠ 实际"。
            # 超时点单列一档：它 ok=False 却**也**跳过 VQE（沿用部分解），
            # 混进 n_dead 会说成"照常重算"，同样是假话。
            for fl in want:
                if _replay_prev(by_flat[fl], cap):
                    n_replay += 1
                    if not by_flat[fl]['ok']:
                        n_carry += 1
                else:
                    n_dead += 1
    if n_replay or n_dead:
        tail = ''
        if n_carry:
            tail += (f'；其中 {n_carry} 点是上次 --point-timeout 超时的部分解，'
                     f'cap 没调大，沿用不重算')
        if n_dead:
            tail += f'；另有 {n_dead} 点断点不可用，照常重算'
        print(f'[resume] 断点命中 {len(ckpt)}/{len(rows)} 行、{n_replay} 点：'
              f'跳过这些点的 VQE，只重建 ψ（~2s/点）{tail}', flush=True)

    tasks = [((i, k), pts, M, maxiter, seed, warm, ckpt.get((i, k), {}), cap,
              engine)
             for (i, k), pts in rows.items()]
    results = {}
    t0 = time.time()
    # spawn：worker 重新 import，不继承父进程线程/BLAS 状态（Linux 上
    # fork-after-qiskit 会死锁，A0 已实测 6 天 0 进度）。Windows 原本即 spawn。
    with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context('spawn')) as pool:
        try:
            for ndone, ((i, k), out) in enumerate(pool.map(_row_worker, tasks), 1):
                for r in out:
                    results[r['flat']] = r
                if ckpt_dir:
                    _save_row_ckpt(ckpt_dir, (i, k), out, M)
                if verbose:
                    nb = sum(1 for r in out if not r['ok'])
                    nt = sum(1 for r in out
                             if str(r['err']).startswith('Timeout:'))
                    tag = ''
                    if nb:
                        tag = (f'  [坏点 {nb}'
                               + (f'，其中超时 {nt}]' if nt else ']'))
                    elif ckpt_dir:
                        tag = '  [落盘]'
                    print(f'  行 {ndone}/{len(tasks)} (t1_idx={i}, U_idx={k}) '
                          f'完成  el={time.time()-t0:.0f}s{tag}', flush=True)
        except BaseException:
            # 别让 ProcessPoolExecutor.__exit__ 的 shutdown(wait=True) 把
            # 已提交但还没跑的行全部 drain 完才把异常交回父进程（A0 实测：
            # 任务 #1 就失败，traceback 却在 6 个任务全跑完之后才出现）。
            # cancel_futures 只能取消**未启动**的；正在跑的那 <=workers 行
            # 挡不住（进程杀不掉），这是能做到的最好情况。
            # cancel_futures 是 3.9+ 才有的关键字参数；服务器是 3.8
            # （/usr/lib/python3.8/concurrent/futures/process.py），直接传会
            # TypeError 把真正的异常顶掉。3.8 上退回裸 shutdown(wait=False)：
            # 代价是没启动的行不会被取消，但至少不崩。
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                pool.shutdown(wait=False)
            raise
    # 按原 idx 顺序重组
    missing = [int(fl) for fl in idx if int(fl) not in results]
    if missing:
        raise RuntimeError(f'{len(missing)} 个点没拿到结果，如 idx='
                           f'{missing[:5]}（worker 被杀？用 --resume 续跑）')
    return [results[int(fl)] for fl in idx]


def kernel_manifold(Veds):
    """ED GS 流形 fidelity：K[i,j] = Tr(P_i P_j)/√(d_i d_j)。
    Veds[i] = (d_i, 2^(4L)) 行向量，行正交归一（sector_gs 返回"行向量"，勿列化）。
    P_i = Σ|φ_a⟩⟨φ_a| 即行态的外积和；归一化使 diag≡1、off-diag∈[0,1]，
    与 K_DQAP 同规可比；d=1 时退化为 |⟨φ|φ⟩|²。
    护栏：d_i ≤ K_ED=8。若误喂列向量 (dim, d)，shape[0]=dim>8 会被断言拦下
    （2026-09-02 修复：旧版按列向量写，d 取到 shape[1]=65536，g 变成
    (65536,65536)=64GB 外积/对 -> [4/4] 无限磨 -> 进程吞内存永不落盘）。"""
    n = len(Veds)
    d = np.array([V.shape[0] for V in Veds], dtype=float)   # 简并度在 axis 0
    for V in Veds:
        assert V.shape[0] <= 8, f'kernel_manifold 收到列向量? V.shape={V.shape}'
    K = np.zeros((n, n))
    for i in range(n):
        Vi = Veds[i]                          # (d_i, dim)
        for j in range(i, n):
            g = Veds[j] @ Vi.conj().T         # (d_j,dim)@(dim,d_i) -> (d_j,d_i) 重叠
            K[i, j] = K[j, i] = float((np.abs(g) ** 2).sum()) / np.sqrt(d[i] * d[j])
    return K


def _conv_str(r):
    """一行 VQE 收敛诊断（A0 与主流程共用）。scipy 不收敛不抛异常，只把
    success 置 False 并在 message 里写原因（如 'STOP: TOTAL NO. OF
    ITERATIONS REACHED LIMIT'），所以这四个字段是分辨"没收敛"的唯一依据。"""
    return (f'nit={r["nit"]} nfev={r["nfev"]} '
            f'success={str(r["success"]):5s}')


# ════════════════════════════════════════════════════════════════════════
# A0 微基准：warm-start 值不值 + 跨对角线 Q 是否塌 -> 定样本量
# ════════════════════════════════════════════════════════════════════════
def micro_bench(t1, t2, U, label, M, maxiter, seed):
    """U=2 层、t1≈2.0 行、跨 t1=t2 对角线 3 点：
        p1 对角线下方（trivial 侧）random-init
        p2 对角线上方（严格拓扑点, label==1）random-init
        p3 = p2 同点 warm-start（x0 = p1 参数）  <- 检验跨线热启动
    全部在**父进程**串行（wave1: p1；wave2: p2 random -> p2 warm）。不用
    ProcessPool：wave1 已使父进程持有 Statevector/密集矩阵的 BLAS 线程状态，
    之后 fork 的 worker 会挂在继承的锁上 -> 死锁（实测 6 天 0 进度）。
    这是切片跑之前唯一要做的成本决策实验（~2.25h 墙钟）。"""
    i_t1 = int(np.argmin(np.abs(t1 - 2.0)))
    i_u = int(np.argmin(np.abs(U - 2.0)))
    v0 = float(t1[i_t1]); uu = float(U[i_u])
    js = [j for j in range(len(t2)) if t2[j] < v0]
    j_b = max(js)                                # 对角线下方紧邻格点（trivial 侧）
    w1 = float(t2[j_b]); lab_b = int(label[i_t1, j_b, i_u])
    # 对角线上方：显式选**严格拓扑点**（label==1）。旧的 j_b+1 会落在 t2=t1 的
    # 临界点（label==2，简并 -> Q 无定义），warm 就测成了"进 gap-closing 点"。
    j_top = next((j for j in range(j_b + 1, len(t2))
                  if label[i_t1, j, i_u] == 1), None)
    if j_top is None:
        print(f'[error] t1={v0:.3f} 行上方无严格拓扑点（label==1），'
              f'A0 的 warm 判据无法定义，退出。')
        return False
    w2 = float(t2[j_top]); lab_a = int(label[i_t1, j_top, i_u])
    if j_top != j_b + 1:
        print(f'[note] 对角线紧邻点 t2={t2[j_b+1]:.3f}（label='
              f'{int(label[i_t1, j_b+1, i_u])}）非拓扑，已跳到严格拓扑点 '
              f't2={w2:.3f}')
    print('=' * 74)
    print(f'A0 微基准 — U={uu:.3f}（U 索引 {i_u}）, t1={v0:.3f}（索引 {i_t1}）')
    print(f'  跨 t1=t2 对角线：t2 下方 {w1:.3f}（label={lab_b}）  '
          f'上方 {w2:.3f}（label={lab_a}）')
    print('=' * 74)

    print(f'[wave 1] p1 (t2={w1:.3f}) random-init …', flush=True)
    r1 = _point_single(v0, w1, uu, M, maxiter, seed)
    if not r1['ok']:
        print(f'[error] p1 失败：{r1["err"]}，A0 判据无法定义，退出。')
        return False
    x1, e1, q1, e01, t1s = r1['x'], r1['E'], r1['Q'], r1['E_ed'], r1['dt']

    print(f'[wave 2] p2 (t2={w2:.3f}) random-init -> warm-start …', flush=True)
    # 依赖：warm 需要 x1 -> 分两波。两任务都在父进程**串行**跑：
    # 不能在 wave1 之后 fork（父进程已被 qiskit Statevector/密集矩阵初始化，
    # fork 出的 worker 挂死锁）——这正是 A0 死锁 6 天的根因。
    r_r = _point_single(v0, w2, uu, M, maxiter, seed, None)
    r_w = _point_single(v0, w2, uu, M, maxiter, seed, x1)
    if not (r_r['ok'] and r_w['ok']):
        print(f'[error] wave2 失败：random={r_r["err"]!r} warm={r_w["err"]!r}，'
              f'A0 判据无法定义，退出。')
        return False
    e_r, q_r, e0_r, t_r = r_r['E'], r_r['Q'], r_r['E_ed'], r_r['dt']
    e_w, q_w, e0_w, t_w = r_w['E'], r_w['Q'], r_w['E_ed'], r_w['dt']

    print('\n结果（t2 上方点，同一格点两种起法）：')
    print(f'  random-init :  Q={q_r:.4f}  ΔE={e_r-e0_r:9.3e}  耗时 {t_r:6.0f}s'
          f'  [{_conv_str(r_r)}]')
    print(f'  warm-start  :  Q={q_w:.4f}  ΔE={e_w-e0_w:9.3e}  耗时 {t_w:6.0f}s'
          f'  [{_conv_str(r_w)}]')
    speedup = t_r / t_w if t_w > 0 else float('nan')
    print(f'  提速 = {speedup:.2f}×   Q 差 = {q_w-q_r:+.4f}')
    print(f'\n参照（下方 trivial 点 random）：Q={q1:.4f}  ΔE={e1-e01:9.3e}'
          f'  耗时 {t1s:6.0f}s  [{_conv_str(r1)}]')
    if not (r_r['success'] and r_w['success']):
        # Q/ΔE 都正常但 success=False 时，上面的"PASS/FAIL"判据其实建立在
        # 未收敛的结果上 —— 这行提示就是为此存在的（2026-09-14 审计补）。
        print('  [注意] 上表 success 非全 True：Q/ΔE 数值仍可用，但这组计时\n'
              '         比的是"跑到各自停止点"，未必是"跑到收敛"的时间差。')

    ok_q = q_w >= max(q_r - 0.02, 0.90)          # warm 不塌 Q（宽松判据）
    ok_t = t_w < t_r                             # warm 至少不更慢
    print('\n' + '═' * 74)
    print('A0 判定')
    print('═' * 74)
    print(f'  ① warm 跨线后 Q 不塌（≥ max(Q_random−0.02, 0.90)）: '
          f'Q_warm={q_w:.4f}  {"PASS" if ok_q else "FAIL"}')
    print(f'  ② warm 不更慢（t_warm < t_random）: '
          f'{t_w:.0f}s vs {t_r:.0f}s  {"PASS" if ok_t else "FAIL"}')
    print('  含义：PASS -> 切片可用 --warm-start（省的是墙钟，样本量可再想）；'
          'FAIL -> 只用 ProcessPool 并行 + --max-pts 控样本')
    np.savez(MICRO_OUT, U=uu, t1=v0, t2_below=w1, t2_above=w2,
             q_random=q_r, q_warm=q_w, q_below=q1,
             dt_random=t_r, dt_warm=t_w, dt_below=t1s,
             de_random=e_r - e0_r, de_warm=e_w - e0_w,
             nit_random=r_r['nit'], nit_warm=r_w['nit'], nit_below=r1['nit'],
             nfev_random=r_r['nfev'], nfev_warm=r_w['nfev'], nfev_below=r1['nfev'],
             ok_q=bool(ok_q), ok_t=bool(ok_t), speedup=float(speedup))
    print(f'\n已存 {os.path.abspath(MICRO_OUT)}')
    return ok_q and ok_t


# ════════════════════════════════════════════════════════════════════════
# 主流程
# ════════════════════════════════════════════════════════════════════════
def main(M=3, maxiter=2000, seed=0, u_idxs=None, max_pts=None,
         workers=None, warm=False, save_ed=False, out=None, micro=False,
         verbose=True, ckpt_dir=None, resume=False, cap=0.0,
         engine='qiskit'):
    t1, t2, U, label = load_grid()               # 原有代码：轴 = 唯一规格来源
    n1, n2, nu = len(t1), len(t2), len(U)

    if micro:
        return 0 if micro_bench(t1, t2, U, label, M, maxiter, seed) else 1

    if u_idxs is None:
        u_idxs = list(range(nu))                 # 默认全层（保底，实际应切片）
    else:
        bad = [k for k in u_idxs if not (0 <= k < nu)]
        if bad:
            print(f'[warn] U 索引越界被忽略：{bad}（有效 0..{nu-1}）')
            u_idxs = [k for k in u_idxs if 0 <= k < nu]
    u_str = '+'.join(f'U{U[iu]:.2f}' for iu in u_idxs)
    workers = workers or os.cpu_count() or 4
    if ckpt_dir is None:                     # 逐行断点默认开（26 行 × ~2KB）
        ckpt_dir = os.path.join(_HERE, f'qkm_grid_M{M}_rows')
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)

    print('=' * 78)
    print(f'③ 切片：DQAP-VQE fidelity kernel  |  L={L} {BOUNDARY} N={N_TARGET} 半满')
    print(f'  U 层={u_str}   M={M}  maxiter={maxiter}  workers={workers}'
          f'  warm={warm}  resume={resume}  engine={engine}'
          f'  单点 VQE 上限={f"{cap:.0f}s" if (cap and cap > 0) else "（关）"}')
    print(f'  断点目录：{ckpt_dir or "（关）"}')
    print('=' * 78)

    idx, t1p, t2p, Up, lab = select_slice(t1, t2, U, label, u_idxs,
                                          max_pts=max_pts)
    n = len(idx)
    if n == 0:
        print('所选 U 层无有效点（全为临界/未定？），退出。')
        return 1
    print(f'[1/4] 选点（剔除临界/未定，U 层={u_str}）: {n} 点'
          f'（triv={int((lab==0).sum())} topo={int((lab==1).sum())}）')

    print(f'[2/4] 逐点 DQAP-VQE（并行 {workers} worker'
          f'{"，" + "行内 t2 链式热启动" if warm else ""}'
          f'{"，断点续跑" if resume else ""}）…', flush=True)
    recs = run_slice(idx, t1p, t2p, Up, lab, M, maxiter, seed, workers, warm,
                     n2, nu, verbose, ckpt_dir=ckpt_dir, resume=resume, cap=cap,
                     engine=engine)

    # —— 失败点筛选：必须**成对**剔除，所有按 idx 对齐的数组一起筛 ——
    # ① 只把坏点从 K_DQAP 里剔、不从 idx 里剔 -> qkm_ml.load_and_align 的
    #    X_C = X_grid.reshape(...)[q["idx"]] 会静默错位（串数据，不报错）。
    # ② NaN 必须一起剔：sv 里一个 NaN 经 kernel_matrix 会传染 K_DQAP 的整行
    #    整列，而 K_DQAP 是 qkm_ml 直接喂 SVC 的输入。
    keep = np.array([bool(r['ok']) and np.isfinite(r['Q']) and np.isfinite(r['E'])
                     for r in recs])
    if not keep.all():
        bad = [r for r, kp in zip(recs, keep) if not kp]
        print(f'[!] {len(bad)}/{len(recs)} 点失败，已成对剔除（idx 与所有逐点'
              f'数组一起筛，下游对齐不受影响）')
        # 超时点单独说清楚：它不是"出错"，是"没算完"。两者的处置完全不同
        # （超时靠调大/关掉 --point-timeout 重啃；异常要先修根因），
        # 混在一句"失败"里会让人按错误的路径去查。
        to = [r for r in bad if str(r['err']).startswith('Timeout:')]
        if to:
            to_h = sum(r['dt'] for r in to) / 3600
            print(f'    其中 {len(to)} 点撞了单点上限（--point-timeout='
                  f'{cap:.0f}s）：不是异常，是**没算完**，共 {to_h:.1f} h。'
                  f'部分解留在断点里 —— 调大（或 --point-timeout 0 关掉）'
                  f'再 --resume 即可重啃这些点')
        for r in bad[:5]:
            print(f'    idx={r["flat"]}  {r["err"]}')
        if len(bad) > 5:
            print(f'    …另有 {len(bad) - 5} 个（全部在断点目录里，同一格式）')
        recs = [r for r, kp in zip(recs, keep) if kp]
        idx, t1p, t2p, Up, lab = (a[keep] for a in (idx, t1p, t2p, Up, lab))
        n = len(idx)
        if n == 0:
            print('[error] 全部点失败，退出（断点已落盘，修好原因后加 --resume）')
            return 1

    xs = np.array([r['x'] for r in recs])
    svs = np.array([r['sv'] for r in recs])
    Es = np.array([r['E'] for r in recs])
    Qs = np.array([r['Q'] for r in recs])
    E0s = np.array([r['E_ed'] for r in recs])
    Veds = [r['V'] for r in recs]
    v_dt = np.array([r['dt'] for r in recs])
    v_ok = np.array([bool(r['success']) for r in recs])
    v_nfev = np.array([r['nfev'] for r in recs])
    v_nit = np.array([r['nit'] for r in recs])

    # 收敛诊断：这三样旧版全丢了，于是"跑到 maxiter 上限停"与"收敛得好"
    # 在输出里长得一模一样（2026-09-14 审计）
    n_nc = int((~v_ok).sum())
    print(f'[2b/4] VQE 收敛：success=False {n_nc}/{n}  '
          f'nit max={v_nit.max()}（maxiter={maxiter}）  '
          f'nfev mean={v_nfev.mean():.0f}  '
          f'墙钟合计 {v_dt.sum()/3600:.1f} h / {v_dt.mean():.0f} s 每点')
    v_reb = np.array([r['dt_rebuild'] for r in recs])
    n_reb = int(np.isfinite(v_reb).sum())
    if n_reb:
        print(f'        其中 {n_reb}/{n} 点来自 --resume 断点：本次只重建 ψ，'
              f'共 {np.nansum(v_reb):.0f} s；上面的墙钟是各点**当初**跑 VQE 的'
              f'时间，不是本次耗时')
    if n_nc:
        cnt = {}
        for r in recs:
            if not r['success']:
                cnt[r['message'][:70]] = cnt.get(r['message'][:70], 0) + 1
        for msg, c in sorted(cnt.items(), key=lambda kv: -kv[1])[:3]:
            print(f'    x{c:<4} {msg}')
        print('    （Q/ΔE 数值仍可用；但若绝大多数 success=False，说明这组 '
              'ftol/gtol 在数值梯度下够不到，拿到的是"停止点"不是"收敛点"）')

    # —— 段间 checkpoint：[2/4]（唯一昂贵段，小时~天级）的输出立即落盘 ——
    # 2026-09-02 事故：收尾段 kernel_manifold 方向 bug 吞掉整段 VQE（24h+
    # 不落盘）。从此 [2/4] 结束即写 .stage2；[3/4]/[4/4]（秒级、可重算）出
    # 任何问题，重跑只需从 .stage2 重建 kernel，不重付 VQE 时间。
    # 注：Veds 形状逐点不同，npz 存不了 list —— 需要的用 --save-ed 另存。
    # 2026-09-14：路径原写 `<npz>.stage2`，但 np.savez 会自动补 .npz，实际
    # 落在 .stage2.npz、打印的却是 .stage2 —— 打印路径 != 真实文件，照日志
    # 去找的人找不到。现在显式带 .npz，打印 == 实际。
    # 且改为跟随 --out：原来固定用默认名，`--out foo.npz` 时 checkpoint 仍
    # 写回 qkm_grid_M{M}.npz.stage2.*，会覆盖无关的既有文件。
    out_path = out or OUT_TMPL.format(M=M)
    st2 = dict(t1_vals=t1, t2_vals=t2, U_vals=U, idx=idx,
               t1=t1p, t2=t2p, U=Up, lab=lab,
               params=xs, E=Es, Q=Qs, E_ed=E0s, svs=svs,
               M=M, maxiter=maxiter, boundary=BOUNDARY, n_target=N_TARGET,
               n_triv=int((lab == 0).sum()), n_topo=int((lab == 1).sum()),
               u_idxs=np.array(u_idxs, dtype=int), warm=bool(warm),
               engine=engine)
    st2_path = out_path + '.stage2.npz'
    np.savez(st2_path, **st2)
    print(f'[checkpoint] VQE 结果已落盘 {os.path.abspath(st2_path)}'
          f'（svs {svs.shape}）—— 后续段崩了不用重跑 VQE', flush=True)

    print(f'\n[3/4] 态品质：Q = |⟨ψ_DQAP|ψ_ED,N8⟩|² '
          f'mean={Qs.mean():.4f} min={Qs.min():.4f}  |  '
          f'ΔE mean={np.mean(Es-E0s):9.3e} max={np.max(np.abs(Es-E0s)):9.3e}')

    print('[4/4] kernel：K_DQAP（VQE 态）+ K_ED（ED 流形，精确参照）…')
    K_DQAP = kernel_matrix(svs)                    # 原有代码：|S S†|²
    K_ED = kernel_manifold(Veds)
    ed_dims = np.array([V.shape[0] for V in Veds])
    n_deg = int((ed_dims > 1).sum())
    print(f'  K_ED 简并点 {n_deg}/{n}（d>1）-> 投影流形 fidelity；'
          f'非简并处 = 单态 |⟨φ|φ⟩|²，同规可比')

    data = dict(t1_vals=t1, t2_vals=t2, U_vals=U, idx=idx,
                t1=t1p, t2=t2p, U=Up, lab=lab,
                K_DQAP=K_DQAP, K_ED=K_ED, ed_dims=ed_dims,
                params=xs, E=Es, Q=Qs, E_ed=E0s,
                svs=svs,          # 见文件头"输出"：让本文件自成一体
                vqe_success=v_ok, vqe_nfev=v_nfev, vqe_nit=v_nit, vqe_dt=v_dt,
                vqe_message=np.array([r['message'] for r in recs],
                                     dtype='U200'),
                M=M, maxiter=maxiter, boundary=BOUNDARY, n_target=N_TARGET,
                n_triv=int((lab == 0).sum()), n_topo=int((lab == 1).sum()),
                u_idxs=np.array(u_idxs, dtype=int), warm=bool(warm),
                engine=engine)
    if save_ed:
        dmax = int(ed_dims.max())
        # 行态布局 (n, dmax, dim)，与 Veds 同口径（V.shape[0]=简并度=行数）
        pad = np.zeros((n, dmax, svs[0].size), dtype=complex)
        for k, V in enumerate(Veds):
            pad[k, :V.shape[0], :] = V          # 简并度不足的行补 0（投影核不用它们）
        data['ed_states'] = pad
    np.savez(out_path, **data)
    print(f'\n结果已存 {os.path.abspath(out_path)}'
          f'（qkm_ml.py 直接 --grid 读；含 K_ED 精确参照核 + ψ_DQAP）')
    if ckpt_dir:
        print(f'断点目录 {os.path.abspath(ckpt_dir)} 可留着供 --resume，'
              f'也可直接删（只存 VQE 参数，~2KB/行）')
    return 0


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument('--M', type=int, default=3)
    p.add_argument('--maxiter', type=int, default=2000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--u-list', type=str, default=None,
                   help='U 轴索引，逗号分隔（如 3,0 -> U=2.00 主 + U=0.00 参照；'
                        '默认全部 0..6）')
    p.add_argument('--max-pts', type=int, default=None,
                   help='确定性随机子集上限（seed=42；warm-start 需整行，'
                        '子集时链的相邻格点可能跳远）')
    p.add_argument('--workers', type=int, default=None,
                   help='ProcessPool 并行数（默认 = CPU 数）')
    p.add_argument('--warm-start', action='store_true',
                   help='行内 t2 链式热启动（先跑 --micro 判定）')
    p.add_argument('--save-ed', action='store_true',
                   help='额外存 ED GS 流形（尺寸 = dmax x 1MB/点，默认只存 K_ED）')
    p.add_argument('--out', type=str, default=None,
                   help='输出 npz 路径（默认 qkm_grid_M{M}.npz，qkm_ml 直接读）')
    p.add_argument('--ckpt-dir', type=str, default=None,
                   help='逐行断点目录（默认 qkm_grid_M{M}_rows/；只存 VQE 参数，'
                        '~2KB/行）')
    p.add_argument('--resume', action='store_true',
                   help='断点续跑：已完成的 (U,t1) 行跳过 VQE，只由参数重建 ψ')
    p.add_argument('--point-timeout', type=float, default=0.0,
                   help='单点 VQE 墙钟上限（秒；0=关；2026-09-22 起默认 0——'
                        '旧默认 7200=2h 与生产实测 5-9h/点冲突、会切掉所有点，'
                        '需要时显式传如 43200）。超时该点'
                        '记为未收敛、从结果里成对剔除（不静默混入统计），断点'
                        '保留其部分解；调大此值再 --resume 即重啃这些点。'
                        '只管 VQE（ψ 重建/ED ~2s 不受影响）；--micro 不受影响')
    p.add_argument('--engine', type=str, default='qiskit',
                   choices=['qiskit', 'sector'],
                   help='能量求值引擎：qiskit=原 Statevector 路径（默认，行为'
                        '与既有结果一致）；sector=(N_up,N_dn) 扇区压缩引擎'
                        '（无损：A/B 23/23，能量差 ~6e-13、态 overlap 1-4e-14；'
                        '本地实测 1310x；sector_engine.py，2026-09-22）')
    p.add_argument('--no-ckpt', action='store_true',
                   help='关掉逐行断点落盘（默认开）')
    p.add_argument('--micro', action='store_true',
                   help='A0 微基准：3 点 warm vs random 定样本量后退出')
    a = p.parse_args()
    u_idxs = None if a.u_list is None else [
        int(x) for x in a.u_list.split(',') if x.strip()]
    sys.exit(main(M=a.M, maxiter=a.maxiter, seed=a.seed, u_idxs=u_idxs,
                  max_pts=a.max_pts, workers=a.workers, warm=a.warm_start,
                  save_ed=a.save_ed, out=a.out, micro=a.micro,
                  ckpt_dir=(False if a.no_ckpt else a.ckpt_dir),
                  resume=a.resume, cap=a.point_timeout, engine=a.engine))
