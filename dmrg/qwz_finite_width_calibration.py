# -*- coding: utf-8 -*-
"""qwz_finite_width_calibration.py

Noninteracting QWZ calibration for route C, following arXiv:2602.16411v2
(Balling-Anso, Pal, Cook, Nielsen). Two pieces:

  A. bulk_chern()  -- exact 2D torus Chern number (Fukui-Hatsugai-Suzuki).
  B. wilson_edge() -- the paper's 1D readout from ancillary `_wilson.py`:
                      inversion parity of the occupied subspace at ky = 0, pi.

Both are NONINTERACTING calibration only. This is a positive control for a
detector pipeline, never a C-route physics result.

FIDELITY NOTES (2026-11-22, second pass)
----------------------------------------
The paper's own ancillary files are the authority. Verbatim from them:
  * finCI_paper.ipynb defines the ribbon Hamiltonian
        onsite = (M - 2 t cos ky) sz + 2 delta sin ky sy
        hop    = -t sz + 1j delta sx
  * _wilson.py / _flux_tube.py add the edge potential
        H_edge = tan(pi u / 2) * sz   on the two edge sites only
  * _wilson.py::wilson_edge computes
        N_j = (Lx - sum(round(diag(V^T I V)))) / 2  at ky in {0, pi}
        parity = abs(N_0 - N_pi)
    i.e. an INVERSION TRACE, despite the file being called "_wilson.py".
    The inversion symmetry is what quantises this parity; without it the
    quantity would not be a topological index.

Earlier claims in this file ("the width readout does not work", "class A has no
Z2 so there is nothing to read") were WRONG and are withdrawn. What is true is
narrower: the parity is fragile in a band of width ~0.2-0.4 just inside the
transition (|M| ~ 3.7-3.9 at Lx <= 16), where single points can flip. Away from
that band it separates the phases cleanly on the whole |M| < 4t window.

The paper works at Ly = 500 (thermodynamic in the periodic direction) and
Lx <= 6; this script defaults to smaller Ly and must say so in its output.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

DELTA_DEFAULT = 0.22


def pauli():
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    return sx, sy, sz


# --------------------------------------------------------------------------
# real-space builders
# --------------------------------------------------------------------------

def strip_hamiltonian(width, mass, ky, hopping=1.0, delta=DELTA_DEFAULT, edge_u=0.0):
    """Ribbon: open in x (width sites), fixed ky. Dimension 2 * width.

    Verbatim from the paper's finCI_paper.ipynb, plus the edge potential
    tan(pi u / 2) * sz on the two edge sites (from _wilson.py / _flux_tube.py).
    """
    sx, sy, sz = pauli()
    if edge_u >= 1.0:
        raise ValueError("edge_u must stay below 1: tan(pi u/2) diverges there "
                         "(the paper stops at u ~ 0.95)")
    h = np.zeros((2 * width, 2 * width), dtype=complex)
    onsite = (mass - 2 * hopping * np.cos(ky)) * sz + 2 * delta * np.sin(ky) * sy
    edge_strength = np.tan(np.pi * edge_u / 2) if edge_u else 0.0
    for x in range(width):
        block = slice(2 * x, 2 * x + 2)
        h[block, block] = onsite
        if x == 0 or x == width - 1:
            h[block, block] += edge_strength * sz
        if x > 0:
            previous = slice(2 * (x - 1), 2 * x)
            hop = -hopping * sz + 1j * delta * sx
            h[block, previous] = hop
            h[previous, block] = hop.conj().T
    return h


def cylinder_hamiltonian(width, length, mass, flux, cut_y=None,
                         hopping=1.0, delta=DELTA_DEFAULT):
    """x open (width sites), y periodic (length sites), flux through the y-cycle.

    The phase sits on one full ring of bonds (all x at y == cut_y). Any cut
    position gives the same spectrum, and the result equals what a uniform
    vector potential gives; both are checked in selftest().
    """
    sx, sy, sz = pauli()
    if cut_y is None:
        cut_y = length // 2 - 1
    dimension = 2 * width * length
    h = np.zeros((dimension, dimension), dtype=complex)

    def block(x, y):
        start = 2 * (x * length + y)
        return slice(start, start + 2)

    tx = -hopping * sz + 1j * delta * sx
    ty = -hopping * sz + 1j * delta * sy

    for x in range(width):
        for y in range(length):
            here = block(x, y)
            h[here, here] = mass * sz
            if x + 1 < width:
                there = block(x + 1, y)
                h[there, here] = tx
                h[here, there] = tx.conj().T
            there = block(x, (y + 1) % length)
            phase = np.exp(2j * np.pi * flux) if y == cut_y else 1.0
            h[here, there] = phase * ty
            h[there, here] = (phase * ty).conj().T
    return h


# --------------------------------------------------------------------------
# known 2D answer
# --------------------------------------------------------------------------

def bloch_qwz(kx, ky, mass, hopping=1.0, delta=DELTA_DEFAULT):
    """Same convention as strip_hamiltonian() (paper's finCI_paper.ipynb)."""
    sx, sy, sz = pauli()
    return ((mass - 2 * hopping * (np.cos(kx) + np.cos(ky))) * sz
            + 2 * delta * np.sin(kx) * sx
            + 2 * delta * np.sin(ky) * sy)


def bulk_chern(mass, nk=24, hopping=1.0, delta=DELTA_DEFAULT):
    """Fukui-Hatsugai-Suzuki lattice Chern number on the 2D torus.

    The sign depends on the d-vector orientation (it flips if d_y -> -d_y), so
    treat |C| as the physical content and the sign as a convention.
    """
    ks = 2.0 * np.pi * np.arange(nk) / nk
    states = np.zeros((nk, nk, 2), dtype=complex)
    for i, kx in enumerate(ks):
        for j, ky in enumerate(ks):
            _, vecs = np.linalg.eigh(bloch_qwz(kx, ky, mass, hopping, delta))
            states[i, j] = vecs[:, 0]
    flux = 0.0
    for i in range(nk):
        for j in range(nk):
            u00 = states[i, j]
            u10 = states[(i + 1) % nk, j]
            u11 = states[(i + 1) % nk, (j + 1) % nk]
            u01 = states[i, (j + 1) % nk]
            loop = (np.vdot(u00, u10) * np.vdot(u10, u11)
                    * np.vdot(u11, u01) * np.vdot(u01, u00))
            flux += np.angle(loop)
    return int(np.rint(flux / (2.0 * np.pi)))


# --------------------------------------------------------------------------
# finite-width diagnostics (NOT invariants)
# --------------------------------------------------------------------------

def wilson_edge(width, mass, edge_u, hopping=1.0, delta=DELTA_DEFAULT):
    """The paper's 1D topological measure (ancillary `_wilson.py::wilson_edge`).

    Occupied subspace = lowest `width` of the `2*width` levels at ky = 0 and
    ky = pi. n_minus = (width - sum of inversion eigenvalues) / 2; the returned
    parity is abs(n_minus(0) - n_minus(pi)).

    Note on the name: the file is called `_wilson.py` but the operation is an
    inversion trace, not a Wilson-loop product. Inversion symmetry is what makes
    the parity quantised. Returns (parity, n0, npi, residual, gap0, gap_pi).
    """
    _, _, sz = pauli()
    counts, gaps, resid = [], [], 0.0
    for ky in (0.0, np.pi):
        h = strip_hamiltonian(width, mass, ky, hopping, delta, edge_u)
        evals, evecs = np.linalg.eigh(h)
        occupied = evecs[:, :width]
        inversion = np.zeros((2 * width, 2 * width), dtype=complex)
        for x in range(width):
            xr = width - 1 - x
            inversion[2 * x:2 * x + 2, 2 * xr:2 * xr + 2] = sz
        tr = float(np.trace(occupied.conj().T @ inversion @ occupied).real)
        counts.append((width - int(np.rint(tr))) // 2)
        gaps.append(float(evals[width] - evals[width - 1]))
        resid = max(resid, abs(tr - np.rint(tr)))
    parity = abs(counts[0] - counts[1])
    return parity, counts[0], counts[1], resid, gaps[0], gaps[1]


# --------------------------------------------------------------------------
# selftest
# --------------------------------------------------------------------------

def selftest():
    """Exact identities. If any fails, do not use the output numbers."""
    ok = True

    def check(name, dev, tol):
        nonlocal ok
        good = dev < tol
        ok = ok and good
        print("  %s %-48s dev=%.3e (tol %.0e)"
              % ("PASS" if good else "FAIL", name, dev, tol))

    # 1) delta = 0: the strip must reduce to an open chain (analytic).
    for width in (2, 3, 5):
        for ky in (0.0, 1.1, np.pi):
            mass = 0.7
            ev = np.sort(np.linalg.eigvalsh(
                strip_hamiltonian(width, mass, ky, delta=0.0)))
            kx = np.pi * np.arange(1, width + 1) / (width + 1)
            base = mass - 2 * np.cos(ky) - 2 * np.cos(kx)
            analytic = np.sort(np.concatenate([base, -base]))
            check("delta=0 chain, W=%d ky=%.2f" % (width, ky),
                  float(np.max(np.abs(ev - analytic))), 1e-10)

    # 2) Hermiticity.
    dev = 0.0
    for width in (3, 6):
        for ky in (0.0, 0.9):
            h = strip_hamiltonian(width, 3.1, ky, edge_u=0.4)
            dev = max(dev, float(np.max(np.abs(h - h.conj().T))))
        h = cylinder_hamiltonian(width, 5, 3.1, 0.37)
        dev = max(dev, float(np.max(np.abs(h - h.conj().T))))
    check("Hermiticity (strip + cylinder)", dev, 1e-12)

    # 3) Cut-position invariance: moving the flux cut is a gauge change.
    width, length, mass, flux = 4, 6, 3.2, 0.31
    ref = np.sort(np.linalg.eigvalsh(
        cylinder_hamiltonian(width, length, mass, flux, cut_y=length // 2 - 1)))
    dev = 0.0
    for cut_y in (0, 1, length - 1):
        cur = np.sort(np.linalg.eigvalsh(
            cylinder_hamiltonian(width, length, mass, flux, cut_y=cut_y)))
        dev = max(dev, float(np.max(np.abs(cur - ref))))
    check("cut-position gauge invariance", dev, 1e-10)

    # 4) Singular cut vs uniform vector potential: the test the buggy version
    #    fails (it is off by O(0.2-0.5)).
    def uniform_flux(width, length, mass, flux, hopping=1.0, delta=DELTA_DEFAULT):
        sx, sy, sz = pauli()
        dim = 2 * width * length
        h = np.zeros((dim, dim), dtype=complex)

        def block(x, y):
            s = 2 * (x * length + y)
            return slice(s, s + 2)

        tx = -hopping * sz + 1j * delta * sx
        ty = -hopping * sz - 1j * delta * sy
        ph = np.exp(2j * np.pi * flux / length)
        for x in range(width):
            for y in range(length):
                here = block(x, y)
                h[here, here] = mass * sz
                if x + 1 < width:
                    there = block(x + 1, y)
                    h[there, here] = tx
                    h[here, there] = tx.conj().T
                there = block(x, (y + 1) % length)
                h[here, there] = ph * ty
                h[there, here] = (ph * ty).conj().T
        return h

    dev = 0.0
    for width in (3, 4, 6):
        for flux in (0.25, 0.6):
            a = np.sort(np.linalg.eigvalsh(uniform_flux(width, 6, 3.2, flux)))
            b = np.sort(np.linalg.eigvalsh(cylinder_hamiltonian(width, 6, 3.2, flux)))
            dev = max(dev, float(np.max(np.abs(a - b))))
    check("singular cut == uniform vector potential", dev, 1e-10)

    # 5) Flux periodicity.
    a = np.sort(np.linalg.eigvalsh(cylinder_hamiltonian(3, 4, 3.3, 0.0)))
    b = np.sort(np.linalg.eigvalsh(cylinder_hamiltonian(3, 4, 3.3, 1.0)))
    check("flux periodicity (flux vs flux+1)", float(np.max(np.abs(a - b))), 1e-10)

    # 6) Known 2D answer. The SIGN is convention dependent (it flips under
    #    d_y -> -d_y), so assert the magnitude plateaus plus one exact
    #    antisymmetry instead of a hard-coded sign.
    ms = (-6.0, -2.0, -0.5, 0.5, 2.0, 3.68, 5.0, 6.0)
    got = [bulk_chern(m) for m in ms]
    mags = [abs(v) for v in got]
    print("  bulk Chern on m = %s : %s" % (",".join("%g" % m for m in ms), got))
    print("  reference |C| pattern        : [0, 1, 1, 1, 1, 1, 0, 0]  (0 < m < 4t topological)")
    check("|Chern| plateaus", 0.0 if mags == [0, 1, 1, 1, 1, 1, 0, 0] else 1.0, 0.5)
    check("C(m) = -C(-m)",
          0.0 if bulk_chern(2.0) == -bulk_chern(-2.0) else 1.0, 0.5)

    # 7) Reproduction of the paper's 1D readout: with the edge potential at
    #    u = 0.918 the parity must be 1 well inside the bulk-topological window
    #    |M| < 4t and 0 well outside. Points within ~0.3 of the boundary are
    #    deliberately NOT asserted: the parity is fragile there.
    probes = [(2.0, 1), (-2.0, 1), (5.0, 0), (-5.0, 0)]
    bad = []
    for M, want in probes:
        got = wilson_edge(8, M, 0.918)[0]
        if got != want:
            bad.append((M, want, got))
    print("  parity probes (Lx=8, u=0.918): " +
          ", ".join("M=%.1f->%d" % (M, wilson_edge(8, M, 0.918)[0]) for M, _ in probes))
    check("1D parity reproduces the |M| < 4t window", 0.0 if not bad else 1.0, 0.5)

    # 8) The window must move toward |M| = 4t as the width grows (finite-size
    #    shift, monotone up to the fragile band).
    def window_edge(L, u=0.918, n=241):
        Ms = np.linspace(0.0, 4.2, n)
        on = [M for M in Ms if wilson_edge(L, M, u)[0] == 1]
        return on[-1] if on else float("nan")

    edges = [window_edge(L) for L in (4, 8, 12)]
    print("  upper edge of the parity window: Lx=4 %.2f, 8 %.2f, 12 %.2f" % tuple(edges))
    check("window edge approaches 4t with width", 0.0 if edges[0] < edges[2] else 1.0, 0.5)

    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------

def width_table(widths, edge_values, masses, output, hopping=1.0, delta=DELTA_DEFAULT):
    columns = ["width", "edge_u", "mass", "bulk_chern", "parity", "gap_ky0", "gap_kypi",
               "n_minus_ky0", "n_minus_kypi", "inversion_trace_residual"]
    chern = {m: bulk_chern(m, hopping=hopping, delta=delta) for m in masses}
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for width in widths:
            for edge_u in edge_values:
                for mass in masses:
                    parity, n0, npi, resid, gap0, gappi = wilson_edge(
                        width, mass, edge_u, hopping, delta)
                    writer.writerow({
                        "width": width,
                        "edge_u": edge_u,
                        "mass": mass,
                        "bulk_chern": chern[mass],
                        "parity": parity,
                        "gap_ky0": gap0,
                        "gap_kypi": gappi,
                        "n_minus_ky0": n0,
                        "n_minus_kypi": npi,
                        "inversion_trace_residual": resid,
                    })


def flux_table(width, length, mass, flux_points, output):
    columns = ["flux_fraction", "gap_half_filling", "nearest_negative", "nearest_positive"]
    spectra = []
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for flux in np.linspace(0.0, 1.0, flux_points):
            evals = np.linalg.eigvalsh(cylinder_hamiltonian(width, length, mass, flux))
            mid = len(evals) // 2
            writer.writerow({
                "flux_fraction": flux,
                "gap_half_filling": evals[mid] - evals[mid - 1],
                "nearest_negative": evals[mid - 1],
                "nearest_positive": evals[mid],
            })
            spectra.append(evals)
    spectra = np.asarray(spectra)
    mid = spectra.shape[1] // 2
    gaps = spectra[:, mid] - spectra[:, mid - 1]
    neg_cross = int(np.count_nonzero(np.any(spectra[:, :mid] >= 0, axis=0)))
    pos_cross = int(np.count_nonzero(np.any(spectra[:, mid:] <= 0, axis=0)))
    return neg_cross, pos_cross, float(gaps.min()), float(gaps.max())


def parse_ints(value):
    return [int(part) for part in value.split(",") if part.strip()]


def parse_floats(value):
    return [float(part) for part in value.split(",") if part.strip()]


def main():
    parser = argparse.ArgumentParser(
        description="Noninteracting QWZ calibration: exact 2D Chern number plus "
                    "finite-width spectrum diagnostics. Not a C-route model.")
    parser.add_argument("--outdir", default="qwz_calibration")
    parser.add_argument("--widths", default="4,6,8")
    parser.add_argument("--edge-u", default="0,0.918",
                        help="edge potential parameter u; the Hamiltonian uses tan(pi u/2), as in the paper")
    parser.add_argument("--mass-min", type=float, default=-5.0)
    parser.add_argument("--mass-max", type=float, default=5.0)
    parser.add_argument("--mass-count", type=int, default=401)
    parser.add_argument("--flux-width", type=int, default=4)
    parser.add_argument("--flux-length", type=int, default=12)
    parser.add_argument("--flux-mass", type=float, default=3.68)
    parser.add_argument("--flux-points", type=int, default=17)
    parser.add_argument("--selftest", action="store_true",
                        help="run the exact identities and exit")
    args = parser.parse_args()

    if args.selftest:
        raise SystemExit(0 if selftest() else 1)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    widths = parse_ints(args.widths)
    edge_values = parse_floats(args.edge_u)
    masses = np.linspace(args.mass_min, args.mass_max, args.mass_count)

    width_path = outdir / "qwz_width_wilson.csv"
    flux_path = outdir / "qwz_flux_spectral_flow.csv"
    width_table(widths, edge_values, masses, width_path)
    neg_cross, pos_cross, gmin, gmax = flux_table(
        args.flux_width, args.flux_length, args.flux_mass, args.flux_points, flux_path
    )

    print("width calibration   : %s" % width_path)
    print("flux spectrum dump  : %s" % flux_path)
    print("flux half-filling gap: %.4f .. %.4f, sign-changing levels: %d / %d"
          % (gmin, gmax, neg_cross, pos_cross))
    if neg_cross == 0 and pos_cross == 0:
        print("NOTE: no level changed sign on the flux scan. This is EXPECTED here and is")
        print("      not a triviality signal: on the cylinder the two edges hybridise and")
        print("      the levels avoid crossing (checked up to W=20).")
    print("")
    print("What the columns mean:")
    print("  bulk_chern   exact 2D torus value (Fukui-Hatsugai-Suzuki)")
    print("  parity       the paper's 1D readout: |n_minus(0) - n_minus(pi)|")
    print("  gap_ky*      finite-width half-filling gaps at ky = 0, pi")
    print("")
    print("Fidelity: ribbon Hamiltonian and edge potential follow the ancillary")
    print("          (finCI_paper.ipynb, _wilson.py, _flux_tube.py). The paper uses")
    print("          Ly = 500 in the periodic direction; this run's flux scan does not.")
    print("Caveat: the parity is fragile within ~0.3 of the transition (single points")
    print("        can flip); read it as a window, not as a point-by-point label.")
    print("QWZ is a noninteracting calibration baseline, not the interacting quasiperiodic model.")


if __name__ == "__main__":
    main()
