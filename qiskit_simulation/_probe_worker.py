#!/usr/bin/env python3
"""Throwaway probe: measure spawn-child cost of importing this project's stack."""
import os, sys, time, multiprocessing
from concurrent.futures import ProcessPoolExecutor

_HERE = os.path.dirname(os.path.abspath(__file__))
for p in (_HERE, os.path.dirname(_HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

def child(i):
    t0 = time.perf_counter()
    import numpy as np
    from qiskit.quantum_info import Statevector
    from dqap_ssh_hubbard import build_ssh_hubbard_hamiltonian
    from dqap_ssh_hubbard_tbc_berry import sector_gs, N_TARGET, DEGEN_TOL
    t_import = time.perf_counter() - t0
    h = build_ssh_hubbard_hamiltonian(4, 1.0, 2.0, 2.0, 'APBC')
    Mh = h.to_matrix(sparse=True).tocsr()
    rss_after_H = None
    try:
        import psutil
        rss_after_H = psutil.Process().memory_info().rss
    except Exception:
        pass
    E0, vals, vecs, nd = sector_gs(Mh, N=N_TARGET, tol=DEGEN_TOL)
    return (i, t_import, Mh.shape, Mh.nnz, float(E0), vecs.shape, nd, rss_after_H)

def main():
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=2,
            mp_context=multiprocessing.get_context('spawn')) as pool:
        for r in pool.map(child, range(2)):
            print(f'child {r[0]}: import={r[1]:.1f}s  H{r[2]} nnz={r[3]} '
                  f'E0={r[4]:.6f} vecs={r[5]} ndeg={r[6]} '
                  f'rss={None if r[7] is None else round(r[7]/2**20)} MiB', flush=True)
    print(f'wall={time.perf_counter()-t0:.1f}s')

if __name__ == '__main__':
    main()
