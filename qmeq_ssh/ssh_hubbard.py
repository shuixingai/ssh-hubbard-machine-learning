# S2: SSH-Hubbard hsingle / coulomb construction (pure numpy, no qmeq dependency)
# Author: auto-generated per qmeq_ssh_brief_20260915.md

import numpy as np


def build_hsingle(L, t1, t2, Vg=0.0):
    """
    Construct single-particle Hamiltonian hsingle of shape (2L, 2L).

    Mapping: s(i, sigma) = 2*i + sigma, i = 0..L-1, sigma = 0(up), 1(down)
    hsingle is block-diagonal in spin: two identical LxL blocks.

    Parameters:
        L : int, number of sites (must be even)
        t1 : float, intra-cell hopping amplitude (>0)
        t2 : float, inter-cell hopping amplitude (>0)
        Vg : float, gate voltage (on-site energy shift, default 0.0)

    Returns:
        hsingle : (2L, 2L) float64 ndarray
    """
    assert L % 2 == 0, "L must be even"
    nsingle = 2 * L
    h = np.zeros((nsingle, nsingle), dtype=np.float64)

    # Build the spinless LxL block (same for both spins)
    h_spin = np.zeros((L, L), dtype=np.float64)

    # Diagonal: gate voltage Vg
    np.fill_diagonal(h_spin, Vg)

    # Intra-cell hopping: (2j, 2j+1) with amplitude -t1
    for j in range(L // 2):
        i_a = 2 * j
        i_b = 2 * j + 1
        h_spin[i_a, i_b] = -t1
        h_spin[i_b, i_a] = -t1

    # Inter-cell hopping: (2j+1, 2j+2) with amplitude -t2
    for j in range(L // 2 - 1):
        i_b = 2 * j + 1
        i_a_next = 2 * j + 2
        h_spin[i_b, i_a_next] = -t2
        h_spin[i_a_next, i_b] = -t2

    # Assemble into spin blocks
    h[0:L, 0:L] = h_spin                    # spin up block
    h[L:2*L, L:2*L] = h_spin                # spin down block

    return h


def build_coulomb(L, U, variant='A'):
    """
    Construct Coulomb tensor of shape (2L, 2L, 2L, 2L).

    Index convention per brief 4.2:
    variant A: coulomb[m_up, m_dn, m_dn, m_up] = U  (gives n_up n_dn)
    variant B: coulomb[m_up, m_dn, m_up, m_dn] = U
    variant C: coulomb[m_up, m_up, m_dn, m_dn] = U

    Parameters:
        L : int, number of sites (must be even)
        U : float, on-site Coulomb repulsion (>=0)
        variant : str, one of {'A', 'B', 'C'}

    Returns:
        coulomb : (2L, 2L, 2L, 2L) float64 ndarray
    """
    assert L % 2 == 0, "L must be even"
    nsingle = 2 * L
    coulomb = np.zeros((nsingle, nsingle, nsingle, nsingle), dtype=np.float64)

    for i in range(L):
        m_up = 2 * i      # spin up index
        m_dn = 2 * i + 1  # spin down index

        if variant == 'A':
            # <m_up m_dn | V | m_dn m_up> -> n_up n_dn
            coulomb[m_up, m_dn, m_dn, m_up] = U
            # Symmetric counterpart for Hermiticity
            coulomb[m_dn, m_up, m_up, m_dn] = U
        elif variant == 'B':
            # <m_up m_dn | V | m_up m_dn>
            coulomb[m_up, m_dn, m_up, m_dn] = U
            coulomb[m_dn, m_up, m_dn, m_up] = U
        elif variant == 'C':
            # <m_up m_up | V | m_dn m_dn>
            coulomb[m_up, m_up, m_dn, m_dn] = U
            coulomb[m_dn, m_dn, m_up, m_up] = U
        else:
            raise ValueError(f"Unknown variant: {variant}. Choose 'A', 'B', or 'C'.")

    return coulomb


def diagonalize_hsingle(L, t1, t2, Vg=0.0):
    """
    Diagonalize hsingle to get single-particle spectrum.
    Returns eigenvalues of the SPINLESS block (L eigenvalues).
    """
    h = build_hsingle(L, t1, t2, Vg)
    # Diagonalize only one spin block (they're identical)
    eigvals, eigvecs = np.linalg.eigh(h[:L, :L])
    return eigvals, eigvecs


def s_index(i, sigma):
    """QMEQ index mapping: s(i, sigma) = 2*i + sigma"""
    return 2 * i + sigma


def site_from_s(s):
    """Inverse mapping: return (i, sigma) from QMEQ index"""
    i = s // 2
    sigma = s % 2
    return i, sigma


if __name__ == "__main__":
    # Quick self-test
    L = 4
    t1 = 1.0
    t2 = 0.893
    U = 2.0
    Vg = 0.0

    h = build_hsingle(L, t1, t2, Vg)
    print(f"hsingle shape: {h.shape}")
    print(f"hsingle diagonal: {np.diag(h)}")
    print(f"Block diagonal check: {np.allclose(h[:L, :L], h[L:, L:])}")

    eigvals, _ = diagonalize_hsingle(L, t1, t2, Vg)
    print(f"Single-particle eigenvalues (spinless block): {eigvals}")

    for var in ['A', 'B', 'C']:
        c = build_coulomb(L, U, variant=var)
        nnz = np.count_nonzero(c)
        print(f"Coulomb variant {var}: nnz={nnz}, shape={c.shape}")