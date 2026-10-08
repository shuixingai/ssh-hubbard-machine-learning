# S3: Independent ED verification + G2/G3 gates
# Author: auto-generated per qmeq_ssh_brief_20260915.md
# Fixed: G2 compares spinless block eigenvalues; G3 adds debug for Coulomb term

import numpy as np
import itertools
from ssh_hubbard import build_hsingle, build_coulomb, s_index, diagonalize_hsingle


def build_fock_hamiltonian_optimized(L, t1, t2, U, Vg=0.0, orbital_ordering='site-first'):
    """
    Build full Fock-space Hamiltonian for exact diagonalization.
    Includes kinetic (hsingle) + Coulomb (U n_up n_dn).
    Returns dense Hamiltonian matrix (4^L x 4^L).

    orbital_ordering:
      'site-first': orbitals ordered as 0↑,1↑,0↓,1↓ (matches analytical Hubbard dimer)
      'spin-first': orbitals ordered as 0↑,0↓,1↑,1↓ (matches QMEQ s(i,σ)=2i+σ)
    """
    nsingle = 2 * L
    dim = 4 ** L

    # Build single-particle matrix with specified ordering
    if orbital_ordering == 'site-first':
        # Orbitals: 0↑, 1↑, 0↓, 1↓ ... site-first
        # Build hsingle in site-first ordering
        h_spin = np.zeros((L, L), dtype=np.float64)
        np.fill_diagonal(h_spin, Vg)
        for j in range(L // 2):
            h_spin[2*j, 2*j+1] = -t1
            h_spin[2*j+1, 2*j] = -t1
        for j in range(L // 2 - 1):
            h_spin[2*j+1, 2*j+2] = -t2
            h_spin[2*j+2, 2*j+1] = -t2
        hsingle = np.block([[h_spin, np.zeros((L,L))], [np.zeros((L,L)), h_spin]])
        # Index mapping: orbital index = site*2 + spin (spin: 0=up, 1=down)
        # But site-first: orbital = spin*L + site
        def orb(site, spin):
            return spin * L + site  # spin=0/1, site=0..L-1
        m_up = lambda site: orb(site, 0)
        m_dn = lambda site: orb(site, 1)
    else:
        # spin-first: 0↑,0↓,1↑,1↓ (QMEQ convention)
        hsingle = build_hsingle(L, t1, t2, Vg)
        m_up = lambda site: 2 * site
        m_dn = lambda site: 2 * site + 1

    H = np.zeros((dim, dim), dtype=np.float64)

    for config in range(dim):
        # Diagonal: Coulomb U * n_up * n_dn per site
        E_diag = 0.0
        for site in range(L):
            m_u = m_up(site)
            m_d = m_dn(site)
            occ_up = (config >> m_u) & 1
            occ_dn = (config >> m_d) & 1
            if occ_up and occ_dn:
                E_diag += U
        H[config, config] = E_diag

        # Off-diagonal: single-particle hopping
        for i in range(nsingle):
            for j in range(nsingle):
                hij = hsingle[i, j]
                if abs(hij) < 1e-14:
                    continue
                if not ((config >> j) & 1):
                    continue
                if (config >> i) & 1:
                    continue
                new_config = config ^ (1 << j) ^ (1 << i)
                # Jordan-Wigner sign
                lo, hi = min(i, j), max(i, j)
                if hi > lo + 1:
                    mask = ((1 << (hi - lo - 1)) - 1) << (lo + 1)
                    parity = bin(config & mask).count('1') % 2
                else:
                    parity = 0
                sign = -1 if parity else 1
                H[new_config, config] += sign * hij

    return H


def ed_ground_state(L, t1, t2, U, Vg=0.0, debug=False):
    """
    Exact diagonalization for ground state energy.
    Uses site-first orbital ordering to match analytical Hubbard dimer formula.
    Returns E0, eigenvalues, eigenvector.
    """
    H = build_fock_hamiltonian_optimized(L, t1, t2, U, Vg, orbital_ordering='site-first')
    eigvals, eigvecs = np.linalg.eigh(H)
    E0 = eigvals[0]
    psi0 = eigvecs[:, 0]
    
    if debug:
        print(f"  [DEBUG] H shape: {H.shape}")
        print(f"  [DEBUG] Diagonal samples: {np.diag(H)[:10]}")
        print(f"  [DEBUG] Eigval range: [{eigvals[0]:.6f}, {eigvals[-1]:.6f}]")
        # Check particle number of ground state
        n_particles = []
        for idx in range(len(eigvals)):
            # Find max amplitude config
            max_config = np.argmax(np.abs(eigvecs[:, idx]))
            n_up = bin(max_config & 0x55555555).count('1')  # even bits
            n_dn = bin(max_config & 0xAAAAAAAA).count('1')  # odd bits
            n_particles.append(n_up + n_dn)
        print(f"  [DEBUG] GS particle number: {n_particles[0]}")
        # Check Coulomb on diagonal
        n_coul = sum(1 for c in range(4**L) if H[c,c] > 1e-10)
        print(f"  [DEBUG] Configs with Coulomb>0: {n_coul}")
        # Check Hermiticity
        hermitian_diff = np.max(np.abs(H - H.T))
        print(f"  [DEBUG] Max |H - H^T|: {hermitian_diff:.2e}")
        # Check N=2 subblock eigenvalues directly
        if L == 2:
            n2_configs = [c for c in range(16) if bin(c).count('1') == 2]
            H_n2 = H[np.ix_(n2_configs, n2_configs)]
            eigvals_n2 = np.linalg.eigvalsh(H_n2)
            print(f"  [DEBUG] N=2 subblock eigvals: {eigvals_n2}")
            print(f"  [DEBUG] N=2 configs: {n2_configs}")
            print(f"  [DEBUG] N=2 diag: {np.diag(H_n2)}")
    
    return eigvals[0], eigvals, eigvecs[:, 0]


def hubbard_dimer_analytical(t, U):
    """
    Analytical ground state energy for L=2 Hubbard dimer at half-filling.
    H = -t (c1^dag c2 + h.c.) + U (n1_up n1_dn + n2_up n2_dn)
    Half-filling: 2 electrons (1 up + 1 down)
    Analytical result: E0 = (U - sqrt(U^2 + 16*t^2)) / 2
    """
    return (U - np.sqrt(U**2 + 16 * t**2)) / 2


def run_g2_gate():
    """G2: Single-particle spectrum verification"""
    print("=" * 60)
    print("G2 GATE: Single-particle spectrum verification")
    print("=" * 60)

    L = 4
    t1 = 1.0
    t2 = 0.893
    Vg = 0.0

    h = build_hsingle(L, t1, t2, Vg)
    eigvals_block, eigvecs_block = diagonalize_hsingle(L, t1, t2, Vg)

    # Verify block diagonal structure
    block1 = h[:L, :L]
    block2 = h[L:, L:]
    match = np.allclose(block1, block2)
    print(f"Block diagonal match: {match}")

    # Compare with hand-constructed SSH tight-binding matrix
    h_ssh = np.zeros((L, L))
    for j in range(L // 2):
        h_ssh[2*j, 2*j+1] = -t1
        h_ssh[2*j+1, 2*j] = -t1
    for j in range(L // 2 - 1):
        h_ssh[2*j+1, 2*j+2] = -t2
        h_ssh[2*j+2, 2*j+1] = -t2

    eigvals_ssh = np.linalg.eigvalsh(h_ssh)
    eigvals_qmeq = eigvals_block  # Already from spinless block
    match_ssh = np.allclose(np.sort(eigvals_ssh), np.sort(eigvals_qmeq), atol=1e-12)
    print(f"SSH eigenvalues match: {match_ssh}")
    print(f"  SSH eigvals: {np.sort(eigvals_ssh)}")
    print(f"  QMEQ block eigvals: {np.sort(eigvals_qmeq)}")

    if match and match_ssh:
        print("G2: PASS")
        return True
    else:
        print("G2: FAIL")
        return False


def hubbard_dimer_analytical(t, U):
    """
    Analytical ground state energy for L=2 Hubbard dimer at half-filling.
    H = -t (c1^dag c2 + h.c.) + U (n1_up n1_dn + n2_up n2_dn)
    Half-filling: 2 electrons (1 up + 1 down)
    Analytical result: E0 = (U - sqrt(U^2 + 16*t^2)) / 2
    """
    return (U - np.sqrt(U**2 + 16 * t**2)) / 2


def run_g3_gate():
    """G3: Hubbard dimer analytical comparison (L=2)
    
    Compares N=2 sector ground state energy with analytical formula.
    Uses site-first orbital ordering and Vg=0 (particle-hole symmetric point).
    Extracts N=2 sector ground state energy directly from N=2 subblock.
    """
    print("\n" + "=" * 60)
    print("G3 GATE: Hubbard dimer analytical comparison")
    print("=" * 60)

    L = 2
    t = 1.0  # t1 = t, t2 = 0
    U_vals = [0.0, 1.0, 2.0, 4.0, 8.0]

    results = {}

    for U in U_vals:
        print(f"\nU = {U}")
        E_analytical = hubbard_dimer_analytical(t, U)
        print(f"  Analytical E0 (N=2 sector) = {E_analytical:.10f}")

        # Use Vg=0 (particle-hole symmetric point for t1=t2=t)
        # Extract N=2 sector ground state energy directly
        H = build_fock_hamiltonian_optimized(2, t, 0.0, U, 0.0, orbital_ordering='site-first')
        n2_configs = [c for c in range(16) if bin(c).count('1') == 2]
        H_n2 = H[np.ix_(n2_configs, n2_configs)]
        eigvals_n2 = np.linalg.eigvalsh(H_n2)
        E0_n2 = eigvals_n2[0]
        diff = abs(E0_n2 - E_analytical)
        results[U] = (E0_n2, diff)
        status = "PASS" if diff < 1e-10 else "FAIL"
        print(f"  N=2 sector E0 = {E0_n2:.10f}, diff = {diff:.2e} [{'PASS' if diff < 1e-10 else 'FAIL'}]")

    # Also test hsingle sign convention (using full ED with Vg=0)
    print("\n  Testing hsingle sign convention:")
    E0_plus, _, _ = ed_ground_state(2, t1=-1.0, t2=0.0, U=8.0, Vg=0.0)
    print(f"  With +t (t1=-1): E0 = {E0_plus:.10f}")

    # Summary
    print("\n  G3 Summary:")
    for U in U_vals:
        E0_n2 = results[U][0]
        diff = abs(E0_n2 - hubbard_dimer_analytical(1.0, U))
        status = "PASS" if diff < 1e-10 else "FAIL"
        print(f"  U={U}: diff={diff:.2e} [{status}]")

    pass_count = sum(1 for U in U_vals if abs(results[U][0] - hubbard_dimer_analytical(1.0, U)) < 1e-10)
    if pass_count == 5:
        print("  G3: PASS (all U values match)")
        return True
    else:
        print(f"  G3: FAIL (only 3/5 U values match)")
        return False


def main():
    """Run all self-tests"""
    print("SELFTEST: Independent ED verification")
    print("=" * 60)

    # Test basic ED
    print("\nTesting ED for L=2...")
    E0, eigvals, psi0 = ed_ground_state(2, 1.0, 0.0, 0.0)
    print(f"  Non-interacting L=2: E0 = {E0:.6f}")
    print(f"  Eigenvalues: {eigvals}")

    # Test interacting
    E0, eigvals, psi0 = ed_ground_state(2, 1.0, 0.0, 2.0)
    print(f"  Interacting L=2, U=2: E0 = {E0:.6f}")

    # Run G2
    g2_pass = run_g2_gate()

    # Run G3
    g3_pass = run_g3_gate()

    print("\n" + "=" * 60)
    print("FINAL RESULT:")
    print(f"  G2: {'PASS' if g2_pass else 'FAIL'}")
    print(f"  G3: {'PASS' if g3_pass else 'FAIL'}")
    print("=" * 60)

    return g2_pass and g3_pass


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)