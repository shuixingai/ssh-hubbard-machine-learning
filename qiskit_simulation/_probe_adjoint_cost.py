"""One-shot cost probe for the DQAP VQE energy evaluation.

Measures the three cost centres named in the adjoint-gradient discussion:

  (1) build_dqap_circuit_spinful  -- Python/Qiskit circuit construction
  (2) Statevector(qc)             -- statevector evolution
  (3) sv.expectation_value(H)     -- Pauli-sum expectation

plus three quantities that need no adjoint code at all:

  (2)  primitive gate count after basis translation (static inventory)
  (2b) a cold/warm/decomposed split of Statevector(qc), to locate the
       dominant cost inside the "evolve" bucket
  (3)  the REAL number of compute_energy invocations during a short run_vqe,
       i.e. how much of the optimizer's work is finite-difference probes.

Denominator note (this file used to get this wrong): the probe share per
optimizer step must be divided by njev (the number of true gradient
evaluations), NOT by nit.  L-BFGS-B takes extra gradient calls inside its
line search, so njev > nit and nit inflates the ratio.

READ-ONLY with respect to the repository: this script imports
dqap_ssh_hubbard and rebinds one name in memory. It writes no data file and
modifies no source file.

Usage:
    python -u _probe_adjoint_cost.py
"""

import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import qiskit
from qiskit import transpile
from qiskit.quantum_info import Statevector

import dqap_ssh_hubbard as dh

# ---------------------------------------------------------------------------
# Configuration.  M=3 matches the production slice (P = 3M = 9).
# ---------------------------------------------------------------------------
L, V, W, U, BD, M = 4, 1.0, 1.0, 2.0, "APBC", 3
N_REPEAT = 10
MAXITER = 3

print("=" * 72)
print(f"qiskit {qiskit.__version__} | numpy {np.__version__} | "
      f"python {sys.version.split()[0]}")
print(f"L={L} v={V} w={W} U={U} boundary={BD} M={M}")
print(f"-> n_qubits={4 * L}   P={3 * M}   FD Jacobian would cost 1+P="
      f"{1 + 3 * M} evals/gradient")
print("=" * 72)
print()

H = dh.build_ssh_hubbard_hamiltonian(L, V, W, U, boundary=BD)
print(f"H: num_qubits={H.num_qubits}  terms={len(H)}")
print()

# ---------------------------------------------------------------------------
# (1) three-way timing of a single energy evaluation
# ---------------------------------------------------------------------------
x = np.random.default_rng(0).uniform(0.0, 0.5, 3 * M)

# untimed warm-up: first call pays one-time import / synthesis caches
_qc = dh.build_dqap_circuit_spinful(L, x, V, W, U, BD)
_sv = Statevector(_qc)
_ = _sv.expectation_value(H).real
del _qc, _sv

tb = te = tx = 0.0
qc = None
for k in range(N_REPEAT):
    t0 = time.perf_counter()
    qc = dh.build_dqap_circuit_spinful(L, x, V, W, U, BD)
    t1 = time.perf_counter()
    sv = Statevector(qc)
    t2 = time.perf_counter()
    _ = sv.expectation_value(H).real
    t3 = time.perf_counter()
    tb += t1 - t0
    te += t2 - t1
    tx += t3 - t2
    print(f"  iter {k:2d}: build={1e3 * (t1 - t0):9.1f} ms  "
          f"evolve={1e3 * (t2 - t1):9.1f} ms  "
          f"expect={1e3 * (t3 - t2):9.1f} ms")

tot = tb + te + tx
print()
print(f"(1) per-eval mean over {N_REPEAT} timed iterations:")
print(f"    build  = {1e3 * tb / N_REPEAT:9.1f} ms  ({100 * tb / tot:5.1f} %)")
print(f"    evolve = {1e3 * te / N_REPEAT:9.1f} ms  ({100 * te / tot:5.1f} %)")
print(f"    expect = {1e3 * tx / N_REPEAT:9.1f} ms  ({100 * tx / tot:5.1f} %)")
print(f"    TOTAL  = {1e3 * tot / N_REPEAT:9.1f} ms per energy evaluation")
print()

# ---------------------------------------------------------------------------
# (2) primitive gate inventory after basis translation (static, no execution)
# ---------------------------------------------------------------------------
print("(2) circuit inventory after basis translation "
      "(basis=[cx,rz,h,x], optimization_level=0):")
try:
    tqc = transpile(qc, basis_gates=["cx", "rz", "h", "x"],
                    optimization_level=0)
    ops = tqc.count_ops()
    print(f"    transpiled circuit: qubits={tqc.num_qubits} "
          f"depth={tqc.depth()}")
    for name, n in sorted(ops.items(), key=lambda kv: -kv[1]):
        print(f"      {name:14s} {n}")
    print(f"    TOTAL primitive ops = {sum(ops.values())}")
    if "pauli_evolution" in ops:
        print("    NOTE: pauli_evolution survived translation -> the gate "
              "count above is NOT the primitive count")
except Exception as exc:
    print(f"    FAILED: {type(exc).__name__}: {exc}")

print()
print(f"    (reference, pre-translation) logical ops: {dict(qc.count_ops())}")
print()

# ---------------------------------------------------------------------------
# (2b) WHERE inside Statevector(qc) does the 1.77 s go?
#
# Hypothesis under test: build_dqap_circuit_spinful only APPENDS
# PauliEvolutionGate objects.  Their .definition (a Lie-Trotter expansion into
# primitive gates) is generated lazily -- inside Statevector(qc), not in the
# build step.  If so, the synthesis bill is charged to the "evolve" bucket,
# and precompiling the ansatz (stage 2) attacks exactly this.
#
# Discriminating measurements:
#   t_cold      fresh circuit object, first Statevector -> current per-eval cost
#   t_warm      SAME object, second Statevector         -> is .definition
#                                                          cached per instance?
#   t_cold2     ANOTHER fresh object, first call        -> control for t_cold
#   t_dec_build decompose(gates_to_decompose=PauliEvolutionGate)
#   t_dec       Statevector on the pre-decomposed circuit -> pure gate
#                                                          application
#   max|delta|  correctness gate: the decomposed state must equal the reference
#
# t_dec is an UPPER bound on a hand-rolled stage-2 evaluator (Qiskit still
# pays per-instruction dispatch), hence t_cold / t_dec is a LOWER bound on the
# stage-2 speedup.
# ---------------------------------------------------------------------------
print("(2b) cold / warm / decomposed split of Statevector(qc):")
try:
    try:
        from qiskit.circuit.library import PauliEvolutionGate as _PEG
        _dec_candidates = [_PEG, "PauliEvolution"]
    except Exception:
        _dec_candidates = ["PauliEvolution"]

    qc_a = dh.build_dqap_circuit_spinful(L, x, V, W, U, BD)
    t0 = time.perf_counter()
    sv_a = Statevector(qc_a)
    t_cold = time.perf_counter() - t0

    t0 = time.perf_counter()
    sv_a2 = Statevector(qc_a)
    t_warm = time.perf_counter() - t0

    qc_b = dh.build_dqap_circuit_spinful(L, x, V, W, U, BD)
    t0 = time.perf_counter()
    sv_b = Statevector(qc_b)
    t_cold2 = time.perf_counter() - t0

    print(f"    t_cold  (fresh qc, 1st Statevector) = {1e3 * t_cold:9.1f} ms"
          f"   <- this is the (1) evolve bucket")
    print(f"    t_warm  (same qc,  2nd Statevector) = {1e3 * t_warm:9.1f} ms"
          f"   ratio t_warm/t_cold = {t_warm / t_cold:.3f}")
    print(f"    t_cold2 (fresh qc2, 1st Statevector) = {1e3 * t_cold2:9.1f} ms"
          f"   ratio t_cold2/t_cold = {t_cold2 / t_cold:.3f}")
    print("      reading: ratio ~1.0 and t_cold2 ~ t_cold  ->  .definition is")
    print("      NOT cached across separately-built circuits: the synthesis is")
    print("      re-paid on EVERY energy evaluation")
    print()

    qc_dec = None
    dec_err = None
    for _tgt in _dec_candidates:
        try:
            t0 = time.perf_counter()
            qc_dec = qc_a.decompose(gates_to_decompose=_tgt)
            t_dec_build = time.perf_counter() - t0
            break
        except Exception as exc:
            dec_err = exc
    if qc_dec is None:
        raise RuntimeError(f"decompose failed for all targets: {dec_err}")

    ops_dec = qc_dec.count_ops()
    print(f"    decompose target used = {_dec_candidates[0]!r}"
          f"  ({1e3 * t_dec_build:.1f} ms to expand)")
    print(f"    decomposed circuit: depth={qc_dec.depth()}  ops={dict(ops_dec)}")
    if "PauliEvolution" in ops_dec or "pauli_evolution" in ops_dec:
        print("    WARNING: PauliEvolution SURVIVED decompose -> t_dec below "
              "is NOT a pure-application measurement")

    t0 = time.perf_counter()
    sv_dec = Statevector(qc_dec)
    t_dec = time.perf_counter() - t0

    t0 = time.perf_counter()
    sv_dec2 = Statevector(qc_dec)
    t_dec_warm = time.perf_counter() - t0

    d_a = float(np.max(np.abs(np.asarray(sv_dec.data) - np.asarray(sv_a.data))))
    d_b = float(np.max(np.abs(np.asarray(sv_dec2.data) -
                              np.asarray(sv_b.data))))
    print()
    print(f"    t_dec   (decomposed circuit) = {1e3 * t_dec:9.1f} ms")
    print(f"    t_dec_warm (same, 2nd call)  = {1e3 * t_dec_warm:9.1f} ms")
    print(f"    max|delta| vs qc_a reference = {d_a:.3e}"
          f"   {'OK' if d_a < 1e-12 else 'FAIL -> decomposition is not exact'}")
    print(f"    max|delta| vs qc_b reference = {d_b:.3e}"
          f"   {'OK' if d_b < 1e-12 else 'FAIL -> decomposition is not exact'}")
    print()
    if t_cold > 0:
        print(f"    share of t_cold NOT explained by plain gate application "
              f"= {(t_cold - t_dec) / t_cold * 100:.1f} %")
    if t_dec > 0:
        print(f"    stage-2 speedup LOWER bound = t_cold / t_dec = "
              f"{t_cold / t_dec:.2f}x")
    print("      reading: t_dec ~0.3 s -> the cost is the PauliEvolution")
    print("      synthesis and stage 2 attacks it directly;")
    print("      t_dec ~1.7 s -> the synthesis is not the bottleneck and")
    print("      stage 2 buys nothing -- look elsewhere.")
except Exception:
    print("    FAILED:")
    traceback.print_exc()

print()

# ---------------------------------------------------------------------------
# (3) real compute_energy invocation count during a short run_vqe
#
# run_vqe resolves compute_energy from module globals at call time, so
# rebinding dh.compute_energy is picked up by the minimize() call inside it.
# This counter reports ACTUAL invocations, independent of how scipy books
# nfev, so it is the ground truth for the finite-difference probe share.
#
# Denominator = njev (true gradient count).  nit is printed too, but only
# labelled as inflated -- L-BFGS-B calls the gradient extra times inside its
# line search, so njev > nit.
# ---------------------------------------------------------------------------
print(f"(3) compute_energy invocations during run_vqe(maxiter={MAXITER}):")
_calls = {"n": 0}
_orig_compute_energy = dh.compute_energy


def _counted(*args, **kwargs):
    _calls["n"] += 1
    return _orig_compute_energy(*args, **kwargs)


dh.compute_energy = _counted
try:
    t0 = time.perf_counter()
    r = dh.run_vqe(L, V, W, U, BD, M, H, maxiter=MAXITER, verbose=False,
                   seed=0)
    wall = time.perf_counter() - t0

    nit = getattr(r, "nit", None)
    nfev = getattr(r, "nfev", None)
    njev = getattr(r, "njev", None)
    print(f"    scipy bookkeeping : nfev={nfev}  nit={nit}  njev={njev}")
    print(f"    patched counter   : compute_energy called "
          f"{_calls['n']} times")
    print(f"    wall              : {wall:.1f} s for {_calls['n']} evals "
          f"= {1e3 * wall / max(1, _calls['n']):.1f} ms/eval")
    print(f"    energy            : {r.fun:.10f}")
    print(f"    success           : {r.success}  msg={r.message}")
    if njev:
        per_grad = _calls["n"] / njev
        print()
        print(f"    REAL evals per GRADIENT = {_calls['n']} / {njev} = "
              f"{per_grad:.2f}")
        print(f"      interpretation: 1.00 = analytic gradient (no probes); "
              f"1+P = {1 + 3 * M} = forward 2-point finite differences")
        if abs(per_grad - (1 + 3 * M)) < 0.05:
            print("      -> MATCHES 1+P exactly: every gradient is 1 shared "
                  "objective value + P FD probes")
    if nit:
        print(f"    (evals per ITERATION = {_calls['n']} / {nit} = "
              f"{_calls['n'] / nit:.2f} -- inflated by line-search gradient "
              f"calls; NOT the probe share)")
    if nfev is not None:
        same = ("same as the patched counter" if nfev == _calls["n"]
                else "DIFFERS from the patched counter")
        print(f"    scipy nfev = {nfev}  ({same})")
except Exception:
    print("    FAILED:")
    traceback.print_exc()
finally:
    dh.compute_energy = _orig_compute_energy

print()
print("done")
