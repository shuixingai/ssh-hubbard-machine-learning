# -*- coding: utf-8 -*-
"""
sector_engine.py -- (N_up, N_dn) 扇区压缩态矢引擎（2026-09-22）

无损依据（逐门验证，见 memory ssh-ml/group-theory-speedup-and-noisy-kernel §2）：
- 初态 build_initial_state_spinful：每 cell 恰 2 电子（1up+1dn）-> N_up=N_dn=L；
- H1/H2 层 = PauliEvolution(XZX+YZY 型 JW hopping)：{|01>,|10>} 二能级旋转，
  逐旋量守恒占据数；HU 层 = ZZ 演化 + RZ，全对角；
- 故整个电路严格活在 (N_up=L, N_dn=L) 扇区：2^(4L) 维中仅 C(2L,L)^2 维合法
  （L=4: 4900/65536，稠密表示 92.5% 是结构性零）。E、Q、fidelity kernel 都只
  依赖扇区内振幅 -> 压缩无损。

门代数（本会话推导，A/B 数值验证见 test_sector_engine_ab.py）：
- exp(-i t (X_i Z_chain X_j + Y_i Z_chain Y_j))：两 Pauli 项对易，和算符只在
  (n_i,n_j)=(0,1)/(1,0) 二维子空间耦合，强度 2s，s=(-1)^(Z 链上占据数和)；
  (0,0)/(1,1) 是零本征值不动态。于是（c=cos 2t, sn=sin 2t）：
      new_a = c*a - i*s*sn*b ;  new_b = c*b - i*s*sn*a
- HU 层全对角可融合：总相角 = alpha*(sum_k z_k - sum_site zz)，alpha=U*theta3/4，
  z=(-1)^n。与 _apply_hu_layer 的 PauliEvolution(ZZ,time=alpha) + rz(-2alpha)
  逐门符号核对一致；代码丢弃的每站点全局相 exp(-i*alpha*I) 不在电路里，
  引擎同样不加 -> 与 Qiskit Statevector 逐位同相（含全局相位）。
- 同一 layer 内不同 cell 的键作用在不相交 qubit 上（对易），但同 cell 的
  up/dn 键共享 qubit -> 严格按 build_dqap_circuit_spinful 的门序施加。

纪律：本文件只新增、不修改任何已验证生产文件；口径 L=4/APBC/N=8/M=3 勿改。
路由（--engine 开关）与上传烟测在 A/B 通过后另行落。
"""
import numpy as np
from qiskit.quantum_info import Statevector

from dqap_ssh_hubbard import build_initial_state_spinful


class SectorEngine:
    """固定 (L, boundary, v, w, U) 的扇区化能量求值器 + 态构建器。

    state(params)  -> 扇区基态矢（dim = C(2L,L)^2；L=4 时 4900）
    energy(params) -> <psi|H|psi>，H = 生产 SparsePauliOp 转 csr 后扇区投影
    embed(psi)     -> 嵌回 2^(4L) 全空间（供与 Qiskit 态直接对比）
    Q(psi, vecs)   -> sum_k |<vecs[k]|psi>|^2（vecs 为全空间 ED 流形行向量）
    """

    def __init__(self, L, boundary, v, w, U, Mh_csr):
        assert boundary in ('PBC', 'APBC')
        self.L, self.boundary = L, boundary
        self.v, self.w, self.U = v, w, U
        nq = 4 * L
        self.nq = nq

        # ---- 扇区基：N_up = N_dn = L（半满） ----
        full = np.arange(1 << nq, dtype=np.int64)
        bits = ((full[:, None] >> np.arange(nq)[None, :]) & 1).astype(np.uint8)
        up_cols = [k for k in range(nq) if k % 4 in (0, 2)]
        dn_cols = [k for k in range(nq) if k % 4 in (1, 3)]
        mask = (bits[:, up_cols].sum(1) == L) & (bits[:, dn_cols].sum(1) == L)
        self.idx = np.where(mask)[0]
        self.dim = self.idx.size
        self.pos = np.full(1 << nq, -1, dtype=np.int64)
        self.pos[self.idx] = np.arange(self.dim)
        self.bits = ((self.idx[:, None] >> np.arange(nq)[None, :])
                     & 1).astype(np.uint8)

        # ---- 初态：Qiskit 构建一次，投影进扇区并断言无泄漏 ----
        sv0 = np.asarray(Statevector(build_initial_state_spinful(L)).data,
                         dtype=complex)
        leak = np.linalg.norm(sv0[self.pos < 0])
        assert leak < 1e-12, f'initial state leaks out of sector: {leak}'
        self.init = sv0[self.idx].copy()
        assert abs(np.linalg.norm(self.init) - 1.0) < 1e-12

        # ---- hopping 键表（结构只依赖 L/boundary；时间由 params 决定） ----
        self.h1_bonds = []
        for c in range(L):
            a_up, a_dn, b_up, b_dn = 4 * c, 4 * c + 1, 4 * c + 2, 4 * c + 3
            self.h1_bonds.append(self._bond(a_up, [a_dn], b_up))
            self.h1_bonds.append(self._bond(a_dn, [b_up], b_dn))
        self.h2_bulk = []
        for c in range(L - 1):
            b_up, b_dn = 4 * c + 2, 4 * c + 3
            aj_up, aj_dn = 4 * (c + 1), 4 * (c + 1) + 1
            self.h2_bulk.append(self._bond(b_up, [b_dn], aj_up))
            self.h2_bulk.append(self._bond(b_dn, [aj_up], aj_dn))
        self.h2_bnd = []
        self.bnd_sign = 1.0
        if boundary in ('PBC', 'APBC'):
            self.bnd_sign = 1.0 if boundary == 'PBC' else -1.0
            bl_up, bl_dn = 4 * L - 2, 4 * L - 1
            self.h2_bnd.append(self._bond(0, list(range(1, bl_up)), bl_up))
            self.h2_bnd.append(self._bond(1, list(range(2, bl_dn)), bl_dn))

        # ---- HU 层对角融合预计算 ----
        zk = 1.0 - 2.0 * self.bits.astype(np.float64)      # (-1)^n_k
        zz = np.zeros(self.dim)
        for c in range(L):
            zz += zk[:, 4 * c] * zk[:, 4 * c + 1]
            zz += zk[:, 4 * c + 2] * zk[:, 4 * c + 3]
        self.hu_angle_unit = zk.sum(1) - zz                # angle = alpha*unit

        # ---- H 扇区投影（一次性） ----
        self.Hs = Mh_csr[np.ix_(self.idx, self.idx)].tocsr()

    def _bond(self, i, zset, j):
        """预计算一个 hopping 键的 (A 位, B 位, 符号) 三元组。"""
        selA = (self.bits[:, i] == 0) & (self.bits[:, j] == 1)
        A = np.where(selA)[0]
        partner = self.idx[A] ^ (np.int64(1) << i) ^ (np.int64(1) << j)
        B = self.pos[partner]
        assert (B >= 0).all(), 'bond partner left the sector'
        if zset:
            par = self.bits[A][:, zset].sum(1) & 1
            s = (1.0 - 2.0 * par).astype(np.float64)
        else:
            s = np.ones(A.size)
        return (A, B, s)

    def _apply_bond(self, psi, bond, t):
        A, B, s = bond
        c = np.cos(2.0 * t)
        sn = np.sin(2.0 * t)
        isi = 1j * (s * sn)
        a = psi[A]
        b = psi[B]
        psi[A] = c * a - isi * b
        psi[B] = c * b - isi * a

    def state(self, params):
        pm = np.asarray(params, dtype=float).reshape(-1, 3)
        psi = self.init.copy()
        for m in range(pm.shape[0]):
            th1, th2, th3 = pm[m]
            t1 = -self.v * th1 / 2.0
            for bond in self.h1_bonds:
                self._apply_bond(psi, bond, t1)
            t2 = -self.w * th2 / 2.0
            for bond in self.h2_bulk:
                self._apply_bond(psi, bond, t2)
            if self.h2_bnd:
                tb = self.bnd_sign * (-self.w * th2 / 2.0)
                for bond in self.h2_bnd:
                    self._apply_bond(psi, bond, tb)
            if self.U != 0.0:
                alpha = self.U * th3 / 4.0
                psi *= np.exp(1j * (alpha * self.hu_angle_unit))
        return psi

    def energy(self, params):
        psi = self.state(params)
        return float(np.real(np.vdot(psi, self.Hs @ psi)))

    def embed(self, psi):
        full = np.zeros(1 << self.nq, dtype=complex)
        full[self.idx] = psi
        return full

    def Q(self, psi, vecs_ed_full):
        Vs = vecs_ed_full[:, self.idx]
        ov = Vs @ psi.conj()
        return float((np.abs(ov) ** 2).sum())
