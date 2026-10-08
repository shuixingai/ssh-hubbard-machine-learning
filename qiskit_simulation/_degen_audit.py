#!/usr/bin/env python3
"""Measure the real ED GS degeneracy n_degen over the full (t1,t2,U) grid,
i.e. exactly the quantity `ed_dims` in qkm_u2_slice.py main()."""
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.dirname(_HERE)
for p in (_HERE, _DATA):
    if p not in sys.path:
        sys.path.insert(0, p)

from dqap_ssh_hubbard import build_ssh_hubbard_hamiltonian
from dqap_ssh_hubbard_tbc_berry import sector_gs, N_TARGET, DEGEN_TOL

L = 4
BOUNDARY = 'APBC'

d = np.load(os.path.join(_DATA, 'topo_dataset_full.npz'))
t1 = np.asarray(d['t1_vals'], float)
t2 = np.asarray(d['t2_vals'], float)
U = np.asarray(d['U_vals'], float)
label = np.asarray(d['label'], np.int8)

n1, n2, nu = len(t1), len(t2), len(U)
deg = np.zeros((n1, n2, nu), dtype=int)
t0 = time.time()
for i in range(n1):
    for j in range(n2):
        for k in range(nu):
            h = build_ssh_hubbard_hamiltonian(L, t1[i], t2[j], U[k], BOUNDARY)
            Mh = h.to_matrix(sparse=True).tocsr()
            _, _, _, nd = sector_gs(Mh, N=N_TARGET, tol=DEGEN_TOL)
            deg[i, j, k] = nd
    print(f'row {i}/{n1}  el={time.time()-t0:.0f}s', flush=True)

np.savez(os.path.join(_HERE, '_degen_audit.npz'), deg=deg,
         t1=t1, t2=t2, U=U, label=label)

print('=' * 70)
print('overall max n_degen =', deg.max())
print('n_degen histogram =', np.bincount(deg.ravel()))
for k, u in enumerate(U):
    layer = deg[:, :, k]
    print(f'U[{k}]={u:.3f}: max={layer.max()}  hist={np.bincount(layer.ravel())}')

# --- replicate select_slice for u-list 3,0 (the documented main command) ---
u_idxs = [0, 3]
sel = [(i, j, k) for i in range(n1) for j in range(n2)
       for k in u_idxs if label[i, j, k] in (0, 1)]
dd = np.array([deg[i, j, k] for (i, j, k) in sel])
print('-' * 70)
print(f'--u-list 3,0 : n_points={len(dd)}  ed_dims.max()={dd.max()}  hist={np.bincount(dd)}')

# full grid (all 7 U layers)
sel_all = [(i, j, k) for i in range(n1) for j in range(n2) for k in range(nu)
           if label[i, j, k] in (0, 1)]
dd_all = np.array([deg[i, j, k] for (i, j, k) in sel_all])
print(f'full grid    : n_points={len(dd_all)}  ed_dims.max()={dd_all.max()}  '
      f'hist={np.bincount(dd_all)}')
