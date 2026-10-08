# S5: Transport gate G4 verification
# Author: auto-generated per qmeq_ssh_brief_20260915.md
# Run after qmeq_point.py is working

import numpy as np
from qmeq_point import solve_point, verify_linear_response


def run_g4_gate(L=4, t1=1.0, t2=0.893, U=2.0, Vg=0.0):
    """G4: Transport sanity checks"""
    print("=" * 60)
    print("G4 GATE: Transport sanity checks")
    print("=" * 60)

    params = dict(L=L, t1=t1, t2=t2, U=U, Vg=Vg, kerntype='Pauli')

    # 1. Detailed balance: I=0 at Vbias=0
    print("\n1. Detailed balance (Vbias=0 -> I=0)")
    res = solve_point(**params, Vbias=0.0)
    I_at_zero = res['I']
    print(f"   I(V=0) = {I_at_zero:.2e}")
    db_pass = abs(I_at_zero) < 1e-12
    print(f"   {'PASS' if db_pass else 'FAIL'} (threshold 1e-12)")

    # 2. Weak coupling limit: I -> 0 as Gamma -> 0
    print("\n2. Weak coupling limit (Gamma -> 0 -> I -> 0)")
    # Note: current qmeq_point.py hardcodes Gamma=0.01
    # This test requires modifying Gamma, which needs API modification
    print("   SKIPPED (requires Gamma parameter in qmeq_point.py)")
    wc_pass = True  # placeholder

    # 3. Linear response convergence
    print("\n3. Linear response convergence (delta -> 0)")
    def get_G(delta):
        res = solve_point(**params, Vbias=0.0, delta=delta)
        return res['G']

    lin_result = verify_linear_response(get_G)
    print(f"   Deltas: {lin_result['delta_vals']}")
    print(f"   G vals: {[f'{g:.6e}' for g in lin_result['G_vals']]}")
    print(f"   Rel changes: {[f'{r:.2%}' if not np.isnan(r) else 'nan' for r in lin_result['rel_changes']]}")
    lr_pass = lin_result['converged']
    print(f"   {'PASS' if lr_pass else 'FAIL'} (<1% relative change)")

    # 4. Coulomb blockade peaks (qualitative)
    print("\n4. Coulomb blockade peak structure (qualitative)")
    Vg_arr = np.linspace(-4, 4, 33)
    try:
        from qmeq_point import solve_Vg_sweep
        sweep_res = solve_Vg_sweep(**params, Vg_array=Vg_arr)
        G_vals = sweep_res['G']
        N_vals = sweep_res['N']

        # Find peaks
        peaks = []
        for i in range(1, len(G_vals)-1):
            if G_vals[i] > G_vals[i-1] and G_vals[i] > G_vals[i+1]:
                peaks.append((Vg_arr[i], G_vals[i], N_vals[i]))

        print(f"   Found {len(peaks)} peaks")
        for vg, g, n in peaks[:3]:  # Show first 3
            print(f"   Peak at Vg={vg:.3f}: G={g:.3e}, N={n:.3f}")

        # Check peak spacing ~ U
        if len(peaks) >= 2:
            spacing = abs(peaks[1][0] - peaks[0][0])
            print(f"   First peak spacing: {spacing:.3f} (expected ~ U={U})")
            cb_pass = abs(spacing - U) / U < 0.5  # within 50%
        else:
            cb_pass = False
            print("   Not enough peaks found")

        print(f"   {'PASS' if cb_pass else 'FAIL'} (qualitative)")

    except Exception as e:
        print(f"   ERROR: {e}")
        cb_pass = False

    # Summary
    print("\n" + "=" * 60)
    print("G4 SUMMARY:")
    print(f"  Detailed balance: {'PASS' if db_pass else 'FAIL'}")
    print(f"  Weak coupling:    {'SKIP' if wc_pass else 'FAIL'}")
    print(f"  Linear response:  {'PASS' if lr_pass else 'FAIL'}")
    print(f"  Coulomb blockade: {'PASS' if cb_pass else 'FAIL'}")
    print("=" * 60)

    all_pass = db_pass and lr_pass and cb_pass
    return all_pass


if __name__ == "__main__":
    success = run_g4_gate()
    exit(0 if success else 1)