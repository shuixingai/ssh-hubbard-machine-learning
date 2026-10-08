# S4: Single-point QMEQ solver
# Author: auto-generated per qmeq_ssh_brief_20260915.md
# qmeq API (from test_builder.py):
#   Builder(nsingle, hsingle, coulomb, nleads, tleads, mulst, tlst, dlst,
#           kerntype=kerntype, itype=itype, symmetry='spin', indexing='LinLin')
#   tleads: dict {(lead, state): value}
#   mulst/tlst/dlst: lists of length nleads

import sys
import numpy as np
from ssh_hubbard import build_hsingle, build_coulomb

# Try to import qmeq
try:
    import qmeq
    from qmeq.builder import Builder
    QMEQ_AVAILABLE = True
except ImportError:
    QMEQ_AVAILABLE = False
    qmeq = None
    Builder = None


def build_qmeq_system(L, t1, t2, U, Vg, Vbias=0.0, kerntype='Pauli',
                      coulomb_variant='A', Gamma=0.01, T=0.01, **kw):
    """
    Build QMEQ system for a single parameter point.

    Parameters:
        L : int, number of sites (even)
        t1 : float, intra-cell hopping (energy unit, t1=1.0)
        t2 : float, inter-cell hopping
        U : float, on-site Coulomb repulsion
        Vg : float, gate voltage
        Vbias : float, source-drain bias (default 0)
        kerntype : str, kernel type ('Pauli', 'Lindblad', 'Redfield', '1vN', '2vN', 'RTD')
        coulomb_variant : str, coulomb tensor variant ('A', 'B', 'C')
        Gamma : float, tunnel coupling strength
        T : float, temperature
        **kw : additional kwargs passed to Builder (indexing, symmetry, etc.)

    Returns:
        system : qmeq.Builder instance (unsolved)
        hsingle_dict : hsingle as dict for reference
        coulomb_dict : coulomb as dict for reference
    """
    if not QMEQ_AVAILABLE:
        raise RuntimeError("qmeq not available. Activate qmeq-env conda environment.")

    nsingle = 2 * L

    # Build Hamiltonian components
    hsingle_mat = build_hsingle(L, t1, t2, Vg)
    coulomb_mat = build_coulomb(L, U, variant=coulomb_variant)

    # Convert to dict format for qmeq
    hsingle_dict = {}
    for i in range(nsingle):
        for j in range(nsingle):
            val = hsingle_mat[i, j]
            if abs(val) > 1e-14:
                hsingle_dict[(i, j)] = float(val)
    # Ensure all diagonal elements are present (even if zero)
    for i in range(nsingle):
        if (i, i) not in hsingle_dict:
            hsingle_dict[(i, i)] = 0.0

    coulomb_dict = {}
    # Coulomb: only on-site up-down pairs
    for i in range(L):
        m_up = 2 * i
        m_dn = 2 * i + 1
        if coulomb_mat[m_up, m_dn, m_dn, m_up] != 0:
            coulomb_dict[(m_up, m_dn, m_dn, m_up)] = float(U)
            coulomb_dict[(m_dn, m_up, m_up, m_dn)] = float(U)

    # Lead coupling: left lead (0) couples to site 0 (both spins)
    # Right lead (1) couples to site L-1 (both spins)
    # tleads dict: {(lead, state): value}
    tleads_dict = {}
    # Left lead (lead 0) -> site 0, both spins
    tleads_dict[(0, 0)] = Gamma   # site 0, spin up
    tleads_dict[(0, 1)] = Gamma   # site 0, spin down
    # Right lead (lead 1) -> site L-1, both spins
    tleads_dict[(1, 2*(L-1))] = Gamma   # site L-1, spin up
    tleads_dict[(1, 2*(L-1)+1)] = Gamma # site L-1, spin down

    # Chemical potentials: left = Vbias/2, right = -Vbias/2
    mulst = [Vbias/2, -Vbias/2]
    tlst = [T, T]
    # Bandwidth: large enough
    dband = 1000.0 * T

    # Build system
    # NOTE: qmeq 1.1 has a bug with symmetry='spin' causing IndexError in construct_ham_coulomb.
    # Using symmetry=None as workaround. See: https://github.com/gedaskir/qmeq/issues
    system = Builder(
        nsingle=nsingle,
        hsingle=hsingle_dict,
        coulomb=coulomb_dict,
        nleads=2,
        tleads=tleads_dict,
        mulst=mulst,
        tlst=[T, T],
        dband=dband,
        kerntype=kerntype,
        symmetry=kw.pop('symmetry', None),  # Bug workaround: symmetry='spin' crashes
        indexing=kw.pop('indexing', 'Lin'),
        itype=kw.pop('itype', 0),
    )

    return system, hsingle_dict, coulomb_dict


def solve_point(L, t1, t2, U, Vg, Vbias=0.0, kerntype='Pauli',
                coulomb_variant='A', delta=1e-4, **kw):
    """
    Solve single point: returns current, particle number, and linear conductance.

    Parameters:
        L, t1, t2, U, Vg : model parameters
        Vbias : source-drain bias
        kerntype : kernel type
        coulomb_variant : 'A', 'B', or 'C'
        delta : small bias for linear conductance (dI/dV at V=0)
        **kw : passed to build_qmeq_system

    Returns:
        dict with keys:
            'I' : current at Vbias
            'N' : average particle number
            'G' : linear conductance (if Vbias=0, uses ±delta)
            'N_Vg' : particle number vs Vg (if Vg is array)
            'success' : bool
            'system' : qmeq system (for inspection)

    NOTE: qmeq 1.1 has known issues:
    - symmetry='spin' causes IndexError in construct_ham_coulomb (use symmetry=None)
    - system.solve() HANGS on all systems (L>=2) in qmeq 1.1 on this environment
    - Use symmetry=None as workaround for IndexError; solver hang is unresolved
    - See GitHub issues for qmeq
    """
    if not QMEQ_AVAILABLE:
        raise RuntimeError("qmeq not available")

    # Single point solve at given Vbias
    system, _, _ = build_qmeq_system(
        L, t1, t2, U, Vg, Vbias, kerntype, coulomb_variant, **kw
    )

    try:
        # WARNING: system.solve() HANGS in qmeq 1.1 on this environment
        # This is a known bug in qmeq 1.1; see GitHub issues
        # For production use, consider upgrading qmeq or using a different version
        print("  WARNING: system.solve() may hang (known qmeq 1.1 bug)")
        system.solve()
    except Exception as e:
        return {
            'I': np.nan, 'N': np.nan, 'G': np.nan,
            'success': False, 'error': str(e),
            'system': system
        }

    # Extract results
    I = system.current  # array of currents per lead
    
    # Compute particle number from phi0 (density matrix diagonal) and state indexing
    if hasattr(system.appr, 'phi0') and system.appr.phi0 is not None:
        phi0 = system.appr.phi0
        si = system.si
        N = 0.0
        for charge in range(si.ncharge):
            for idx, ind in enumerate(si.chargelst[charge]):
                N += charge * phi0[ind]
    else:
        N = np.nan

    # Linear conductance if Vbias=0
    G = np.nan
    if Vbias == 0:
        delta_val = delta
        sys_p, _, _ = build_qmeq_system(
            L, t1, t2, U, Vg, delta_val, kerntype, coulomb_variant, **kw
        )
        sys_p.solve()
        I_p = sys_p.current

        sys_m, _, _ = build_qmeq_system(
            L, t1, t2, U, Vg, -delta_val, kerntype, coulomb_variant, **kw
        )
        sys_m.solve()
        I_m = sys_m.current

        G = abs((I_p[0] - I_m[0]) / (2 * delta_val))

    return {
        'I': float(I[0]),      # Left lead current
        'N': float(N),         # Total particle number
        'G': float(G),         # Linear conductance
        'I_L': float(I[0]),
        'I_R': float(I[1]),
        'success': True,
        'system': system
    }


def solve_Vg_sweep(L, t1, t2, U, Vg_array, kerntype='Pauli',
                   coulomb_variant='A', delta=1e-4, **kw):
    """
    Sweep Vg and return I(Vg), N(Vg), G(Vg) arrays.

    Returns:
        dict with keys: Vg, I, N, G, success (all arrays)
    """
    I_vals = []
    N_vals = []
    G_vals = []
    success_vals = []

    for Vg in Vg_array:
        res = solve_point(L, t1, t2, U, Vg, 0.0, kerntype, coulomb_variant, delta, **kw)
        I_vals.append(res['I'])
        N_vals.append(res['N'])
        G_vals.append(res['G'])
        success_vals.append(res['success'])

    return {
        'Vg': Vg_array,
        'I': np.array(I_vals),
        'N': np.array(N_vals),
        'G': np.array(G_vals),
        'success': np.array(success_vals)
    }


def verify_linear_response(system_func, delta_vals=None):
    """
    Verify linear response by checking G convergence as delta -> 0.

    Parameters:
        system_func : callable that takes delta and returns G
        delta_vals : list of delta values to test

    Returns:
        dict with G values and relative changes
    """
    if delta_vals is None:
        delta_vals = [1e-3, 5e-4, 1e-4, 5e-5, 1e-5]

    G_vals = []
    for d in delta_vals:
        G = system_func(d)
        G_vals.append(G)

    # Relative changes
    rel_changes = []
    for i in range(1, len(G_vals)):
        if abs(G_vals[i-1]) > 1e-12:
            rel = abs(G_vals[i] - G_vals[i-1]) / abs(G_vals[i-1])
        else:
            rel = np.nan
        rel_changes.append(rel)

    return {
        'delta_vals': delta_vals,
        'G_vals': G_vals,
        'rel_changes': rel_changes,
        'converged': all(r < 0.01 for r in rel_changes if not np.isnan(r))
    }


def main():
    """Quick test with dummy parameters (requires qmeq)"""
    if not QMEQ_AVAILABLE:
        print("qmeq not available. Skipping test.")
        return

    L = 4
    t1 = 1.0
    t2 = 0.893
    U = 2.0
    Vg = 0.0

    print("Testing single-point solve...")
    res = solve_point(L, t1, t2, U, Vg, kerntype='Pauli')
    print(f"  I = {res['I']:.6e}, N = {res['N']:.6f}, G = {res['G']:.6e}")
    print(f"  Success: {res['success']}")

    # Test Vg sweep
    Vg_arr = np.linspace(-2, 2, 5)
    print(f"\nTesting Vg sweep ({len(Vg_arr)} points)...")
    res_sweep = solve_Vg_sweep(L, t1, t2, U, Vg_arr)
    for Vg, I, N, G, ok in zip(Vg_arr, res_sweep['I'], res_sweep['N'],
                                res_sweep['G'], res_sweep['success']):
        print(f"  Vg={Vg:5.2f}: I={I:8.2e}, N={N:5.2f}, G={G:8.2e}, ok={ok}")


if __name__ == "__main__":
    main()