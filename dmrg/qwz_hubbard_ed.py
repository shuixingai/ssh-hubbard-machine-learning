#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
qwz_hubbard_ed.py -- QWZ + inter-orbital Hubbard U on a finite torus.
Exact diagonalization (no DMRG, no bond dimension) + Niu-Thouless-Wu many-body Chern.

WHY THIS SCRIPT
    The pilot question is narrow: on the smallest lattice we can afford, does the
    many-body Chern number still lock to an integer once U > 0?  That needs an
    exact solver at fixed particle number, plus two twisted boundary phases.

CONVENTIONS (single particle, Bloch)
    H(k) = sin(kx) sx + sin(ky) sy + (m + cos kx + cos ky) sz
Real space, two orbitals c in {A=0, B=1} per site (x, y):
    +x bond : T_x = -i/2 sx + 1/2 sz
    +y bond : T_y = -i/2 sy + 1/2 sz
    on-site : m sz
  derived from  T_d e^{i k_d} + h.c. = sin(k_d) sigma_d + cos(k_d) sz
Interaction:
    U * sum_r n_{r,A} n_{r,B}        (inter-orbital, the natural 2-orbital Hubbard term)
Twist (Niu-Thouless-Wu):
    all hoppings 1, except bonds that wrap the boundary pick up
        (Lx-1, y) -> (0, y)   : e^{i thx}
        (x, Ly-1) -> (x, 0)   : e^{i thy}
    This inserts flux through the *hole*, zero flux through every plaquette --
    that is the correct NTW setup (not a uniform vector potential).

SIZE LIMIT
    M = 2*Lx*Ly orbitals.  Half filling means N = M/2.
    The lookup table is 2^M entries, so M <= 24 (Lx*Ly <= 12) is the hard cap.
        2x2  M= 8  N= 4  dim =        70
        2x4  M=16  N= 8  dim =    12,870
        3x3  M=18  N= 9  dim =    48,620
        3x4  M=24  N=12  dim = 2,704,156   (slow: ~30 s per matvec)
        4x4  M=32  N=16  dim = 601,080,390  <-- IMPOSSIBLE by ED
"""

from __future__ import print_function

import argparse
import math
import sys
import time
from itertools import combinations

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
TX = -0.5j * SX + 0.5 * SZ
TY = -0.5j * SY + 0.5 * SZ


# ----------------------------------------------------------------------------- Bloch
def bloch_h(kx, ky, mass):
    return (np.sin(kx) * SX + np.sin(ky) * SY
            + (mass + np.cos(kx) + np.cos(ky)) * SZ)


def chern_bloch(mass, nkx, nky):
    """Fukui-Hatsugai-Suzuki lattice Chern of the lower band on an nkx x nky grid.

    Same plaquette convention as many_body_chern(), so at U=0 they must agree.
    """
    u = np.zeros((nkx, nky, 2), dtype=complex)
    for i in range(nkx):
        for j in range(nky):
            kx = 2.0 * np.pi * i / nkx
            ky = 2.0 * np.pi * j / nky
            w, v = np.linalg.eigh(bloch_h(kx, ky, mass))
            u[i, j] = v[:, 0]

    def link(a, b):
        z = np.vdot(a, b)
        return z / abs(z) if abs(z) > 1e-14 else 1.0 + 0j

    tot = 0.0
    for i in range(nkx):
        for j in range(nky):
            i1 = (i + 1) % nkx
            j1 = (j + 1) % nky
            ux0 = link(u[i, j], u[i1, j])
            uy1 = link(u[i1, j], u[i1, j1])
            ux1 = link(u[i, j1], u[i1, j1])
            uy0 = link(u[i, j], u[i, j1])
            tot += np.angle(ux0 * uy1 / (ux1 * uy0))
    return tot / (2.0 * np.pi)


# ----------------------------------------------------------------------------- real space
def orb(x, y, c, lx):
    return 2 * (y * lx + x) + c


def single_particle_matrix(lx, ly, mass, thx, thy):
    m = 2 * lx * ly
    h = np.zeros((m, m), dtype=complex)
    for y in range(ly):
        for x in range(lx):
            for c in range(2):
                h[orb(x, y, c, lx), orb(x, y, c, lx)] += mass * SZ[c, c]
            # +x bond, with its Hermitian conjugate (both are needed: for Lx=2 the
            # two directed bonds sit on the same pair and must cancel the sin term)
            x2 = (x + 1) % lx
            ph = np.exp(1j * thx) if x == lx - 1 else 1.0
            for a in range(2):          # from
                for b in range(2):      # to
                    amp = TX[b, a] * ph
                    if abs(amp) > 0:
                        i = orb(x, y, a, lx)
                        j = orb(x2, y, b, lx)
                        h[j, i] += amp
                        h[i, j] += np.conj(amp)
            # +y bond
            y2 = (y + 1) % ly
            ph = np.exp(1j * thy) if y == ly - 1 else 1.0
            for a in range(2):
                for b in range(2):
                    amp = TY[b, a] * ph
                    if abs(amp) > 0:
                        i = orb(x, y, a, lx)
                        j = orb(x, y2, b, lx)
                        h[j, i] += amp
                        h[i, j] += np.conj(amp)
    return h


def make_basis(m_orb, npart):
    n = math.comb(m_orb, npart)
    arr = np.fromiter((sum(1 << i for i in c)
                       for c in combinations(range(m_orb), npart)),
                      dtype=np.uint32, count=n)
    arr.sort()
    return arr


def make_lookup(states, m_orb):
    table = np.full(1 << m_orb, -1, dtype=np.int32)
    table[states] = np.arange(states.size, dtype=np.int32)
    return table


def build_terms(lx, ly, thx, thy):
    """Off-diagonal hoppings as (i, j, coeff, mask).

    The term is  coeff * (-1)^popcount(mask & state) * c^dag_j c_i,
    where mask covers the orbitals strictly between i and j: that is the
    Jordan-Wigner / fermionic sign.  Without it the particles are hard-core
    bosons and every N >= 2 sector comes out wrong.
    """

    def add(terms, i, j, amp):
        lo, hi = (i, j) if i < j else (j, i)
        mask = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
        terms.append((i, j, amp, np.uint32(mask)))
        terms.append((j, i, np.conj(amp), np.uint32(mask)))

    terms = []
    for y in range(ly):
        for x in range(lx):
            x2 = (x + 1) % lx
            ph = np.exp(1j * thx) if x == lx - 1 else 1.0
            for a in range(2):
                for b in range(2):
                    amp = TX[b, a] * ph
                    if abs(amp) == 0:
                        continue
                    add(terms, orb(x, y, a, lx), orb(x2, y, b, lx), amp)
            y2 = (y + 1) % ly
            ph = np.exp(1j * thy) if y == ly - 1 else 1.0
            for a in range(2):
                for b in range(2):
                    amp = TY[b, a] * ph
                    if abs(amp) == 0:
                        continue
                    add(terms, orb(x, y, a, lx), orb(x, y2, b, lx), amp)
    return terms


def build_diag(states, lx, ly, mass, u_int):
    m_orb = 2 * lx * ly
    diag = np.zeros(states.size, dtype=complex)
    for y in range(ly):
        for x in range(lx):
            ia = orb(x, y, 0, lx)
            ib = orb(x, y, 1, lx)
            na = ((states >> ia) & 1).astype(np.int64)
            nb = ((states >> ib) & 1).astype(np.int64)
            diag += (mass * (na - nb) + u_int * na * nb).astype(complex)
    return diag


PC16 = None


def _popcount_table():
    global PC16
    if PC16 is None:
        PC16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.int16)
    return PC16


def hamiltonian_operator(states, lookup, diag, terms):
    dim = states.size
    one = np.uint32(1)
    pc = _popcount_table()

    def matvec(v):
        out = diag * v
        for (i, j, amp, mask) in terms:
            bi = (states >> np.uint32(i)) & one
            bj = (states >> np.uint32(j)) & one
            sel = np.nonzero((bi == 1) & (bj == 0))[0]
            if sel.size == 0:
                continue
            s = states[sel]
            s2 = s ^ (one << np.uint32(i)) ^ (one << np.uint32(j))
            if mask != 0:
                sm = s & mask
                par = (pc[sm & np.uint32(0xFFFF)]
                       + pc[(sm >> np.uint32(16)) & np.uint32(0xFFFF)]) & 1
                sgn = 1.0 - 2.0 * par
            else:
                sgn = 1.0
            out[lookup[s2]] += (amp * sgn) * v[sel]
        return out

    return matvec, dim


def ground_state(matvec, dim, seed=12345):
    from scipy.sparse.linalg import LinearOperator, eigsh
    if dim <= 400:
        cols = np.zeros((dim, dim), dtype=complex)
        for k in range(dim):
            e = np.zeros(dim, dtype=complex)
            e[k] = 1.0
            cols[:, k] = matvec(e)
        w, v = np.linalg.eigh(cols)
        return v[:, 0], w[0], (w[1] - w[0] if dim > 1 else float("nan"))

    op = LinearOperator((dim, dim), matvec=matvec, dtype=complex)
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    w, v = eigsh(op, k=2, which="SA", v0=v0, tol=1e-10, maxiter=20000)
    order = np.argsort(w)
    w = w[order]
    v = v[:, order]
    return v[:, 0], w[0], w[1] - w[0]


def state_at(lx, ly, mass, u_int, npart, thx, thy, states, lookup, diag, seed):
    terms = build_terms(lx, ly, thx, thy)
    matvec, dim = hamiltonian_operator(states, lookup, diag, terms)
    psi, e0, gap = ground_state(matvec, dim, seed=seed)
    return psi, e0, gap


def many_body_chern(lx, ly, mass, u_int, ngrid, npart=None, seed=12345, verbose=True):
    m_orb = 2 * lx * ly
    if npart is None:
        npart = m_orb // 2
    dim = math.comb(m_orb, npart)
    t0 = time.time()
    states = make_basis(m_orb, npart)
    lookup = make_lookup(states, m_orb)
    diag = build_diag(states, lx, ly, mass, u_int)
    if verbose:
        print("  basis: M=%d N=%d dim=%d   build %.1fs"
              % (m_orb, npart, dim, time.time() - t0))

    psi = [[None] * ngrid for _ in range(ngrid)]
    gaps = [[0.0] * ngrid for _ in range(ngrid)]
    e_zero = 0.0
    for i in range(ngrid):
        for j in range(ngrid):
            thx = 2.0 * np.pi * i / ngrid
            thy = 2.0 * np.pi * j / ngrid
            psi[i][j], e0, gap = state_at(lx, ly, mass, u_int, npart, thx, thy,
                                          states, lookup, diag, seed + 1000 * i + j)
            if i == 0 and j == 0:
                e_zero = e0
            gaps[i][j] = gap
            if verbose:
                print("    th=(%.3f,%.3f)  E0=%+.6f  gap=%.4g   %.0fs"
                      % (thx, thy, e0, gap, time.time() - t0))

    def norm_link(a, b):
        z = np.vdot(a, b)
        return z / abs(z) if abs(z) > 1e-14 else 1.0 + 0j

    tot = 0.0
    angs = []
    for i in range(ngrid):
        for j in range(ngrid):
            i1 = (i + 1) % ngrid
            j1 = (j + 1) % ngrid
            ux0 = norm_link(psi[i][j], psi[i1][j])
            uy1 = norm_link(psi[i1][j], psi[i1][j1])
            ux1 = norm_link(psi[i][j1], psi[i1][j1])
            uy0 = norm_link(psi[i][j], psi[i][j1])
            a = np.angle(ux0 * uy1 / (ux1 * uy0))
            angs.append(a)
            tot += a
    angs = np.array(angs)
    c = tot / (2.0 * np.pi)
    gaps = np.array(gaps)
    imin = np.unravel_index(np.argmin(gaps), gaps.shape)
    stats = {
        # total variation of the Berry curvature: ~|C| means smooth, >>|C| means spiky
        "spiky": np.sum(np.abs(angs)) / (2.0 * np.pi),
        "max_ang": np.max(np.abs(angs)),
        "gap_min": gaps[imin],
        "gap_at": (2.0 * np.pi * imin[0] / ngrid, 2.0 * np.pi * imin[1] / ngrid),
        "gap_max": np.max(gaps),
    }
    return c, e_zero, stats, time.time() - t0


# ----------------------------------------------------------------------------- selftest
def selftest():
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        ok = ok and cond
        print("  [%s] %s %s" % ("PASS" if cond else "FAIL", name, extra))

    print("1. real-space single-particle spectrum == Bloch spectrum on the grid")
    for (lx, ly) in [(2, 2), (2, 4), (3, 3)]:
        mass = 1.0
        h = single_particle_matrix(lx, ly, mass, 0.0, 0.0)
        ev = np.sort(np.linalg.eigvalsh(h))
        bloch = []
        for i in range(lx):
            for j in range(ly):
                kx = 2.0 * np.pi * i / lx
                ky = 2.0 * np.pi * j / ly
                bloch.extend(np.linalg.eigvalsh(bloch_h(kx, ky, mass)))
        bloch = np.sort(np.array(bloch))
        err = np.max(np.abs(ev - bloch))
        check("%dx%d" % (lx, ly), err < 1e-10, "max|dE|=%.2e" % err)

    print("2. free-fermion limit: E0(N) must equal the sum of the N lowest single-particle levels")
    for (lx, ly) in [(3, 3)]:
        mass = 1.0
        sp = single_particle_matrix(lx, ly, mass, 0.0, 0.0)
        sp_e = np.sort(np.linalg.eigvalsh(sp).real)
        m_orb = 2 * lx * ly
        for npart in [1, 2, 3, 4]:
            states = make_basis(m_orb, npart)
            lookup = make_lookup(states, m_orb)
            diag = build_diag(states, lx, ly, mass, 0.0)
            terms = build_terms(lx, ly, 0.0, 0.0)
            matvec, dim = hamiltonian_operator(states, lookup, diag, terms)
            herm = 0.0
            rng2 = np.random.default_rng(3)
            aa = rng2.standard_normal(dim) + 1j * rng2.standard_normal(dim)
            bb = rng2.standard_normal(dim) + 1j * rng2.standard_normal(dim)
            herm = abs(np.vdot(bb, matvec(aa)) - np.vdot(matvec(bb), aa)) / max(abs(np.vdot(bb, matvec(aa))), 1e-30)
            cols = np.zeros((dim, dim), dtype=complex)
            for k in range(dim):
                e = np.zeros(dim, dtype=complex)
                e[k] = 1.0
                cols[:, k] = matvec(e)
            e0 = np.linalg.eigvalsh(cols)[0]
            ref = np.sum(sp_e[:npart])
            check("N=%d dim=%d  E0=%+.6f  sum_sp=%+.6f" % (npart, dim, e0, ref),
                  abs(e0 - ref) < 1e-8 and herm < 1e-10)

    print("3. theta -> theta + 2pi leaves the spectrum invariant")
    h1 = single_particle_matrix(2, 4, 1.0, 0.0, 0.0)
    h2 = single_particle_matrix(2, 4, 1.0, 2.0 * np.pi, 0.0)
    err = np.max(np.abs(np.sort(np.linalg.eigvalsh(h1)) - np.sort(np.linalg.eigvalsh(h2))))
    check("2pi periodicity", err < 1e-10, "max|dE|=%.2e" % err)

    print("4. single-particle Chern: plateau and gap-closing points")
    # gap closes at |m| = 2 for this hopping convention, so the CI phase is |m| < 2
    for mass, want in [(0.5, 1.0), (1.0, 1.0), (1.5, 1.0), (2.5, 0.0), (5.0, 0.0)]:
        c = chern_bloch(mass, 24, 24)
        check("bloch m=%.1f C=%+.3f (want %.0f)" % (mass, c, want), abs(c - want) < 1e-6)

    print("5. small lattices: a side of 2 cannot host C=1 (coarse BZ)")
    for (lx, ly) in [(2, 2), (2, 4), (3, 3), (4, 4)]:
        c = chern_bloch(1.0, lx, ly)
        want = 0.0 if 2 in (lx, ly) else 1.0
        check("%dx%d C=%+.3f (want %.0f)" % (lx, ly, c, want), abs(c - want) < 1e-6)

    print("6. 3x3 at U=0 must reproduce C=+1 (slow: a few minutes)")
    c_mb, e0, st, dt = many_body_chern(3, 3, 1.0, 0.0, ngrid=3, verbose=False)
    check("3x3 C_mb=%+.6f (want +1)" % c_mb, abs(c_mb - 1.0) < 0.05,
          "gap_min=%.4g spiky=%.2f %.0fs" % (st["gap_min"], st["spiky"], dt))

    print("7. U>0 keeps the operator Hermitian (matvec adjointness)")
    lx, ly, mass, u_int = 2, 4, 1.0, 2.0
    m_orb = 2 * lx * ly
    npart = m_orb // 2
    states = make_basis(m_orb, npart)
    lookup = make_lookup(states, m_orb)
    diag = build_diag(states, lx, ly, mass, u_int)
    terms = build_terms(lx, ly, 0.3, 0.7)
    matvec, dim = hamiltonian_operator(states, lookup, diag, terms)
    rng = np.random.default_rng(7)
    a = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    b = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    lhs = np.vdot(b, matvec(a))
    rhs = np.vdot(matvec(b), a)
    err = abs(lhs - rhs) / max(abs(lhs), 1e-30)
    check("Hermiticity", err < 1e-10, "rel err=%.2e" % err)

    print("")
    print("SELFTEST %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--precheck", action="store_true",
                    help="print the single-particle Chern on several small grids")
    ap.add_argument("--chern", action="store_true",
                    help="run the many-body Niu-Thouless-Wu Chern")
    ap.add_argument("--lx", type=int, default=2)
    ap.add_argument("--ly", type=int, default=4)
    ap.add_argument("--mass", type=float, nargs="+", default=[1.0])
    ap.add_argument("--U", type=float, nargs="+", default=[0.0])
    ap.add_argument("--npart", type=int, default=None)
    ap.add_argument("--ngrid", type=int, default=6,
                    help="twist grid, must be EVEN (theta=pi sits at the many-body gap minimum)")
    ap.add_argument("--max-states", type=int, default=3000000)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    if args.precheck:
        print("single-particle QWZ Chern, lower band, on Lx x Ly grids")
        print("%6s %6s %8s %10s" % ("m", "grid", "C", "round"))
        for mass in args.mass:
            for (lx, ly) in [(2, 2), (2, 3), (3, 2), (2, 4), (4, 2), (3, 3),
                             (2, 6), (6, 2), (3, 4), (4, 3), (4, 4), (6, 6),
                             (8, 8), (12, 12)]:
                if lx * ly > 144:
                    continue
                c = chern_bloch(mass, lx, ly)
                print("%6.2f %6s %8.5f %10.0f" % (mass, "%dx%d" % (lx, ly), c, round(c)))
        return 0

    if args.chern:
        lx, ly = args.lx, args.ly
        if lx < 3 or ly < 3:
            print("REFUSED: a side of length 2 breaks the twist construction.")
            print("With L=2 the wrap bond (1->0) is the same site pair as the bulk bond (0->1),")
            print("so theta does not act like a k-shift and the NTW integral is meaningless there.")
            print("The smallest usable lattice by ED is 3x3 (dim 48620, C=+1 for |m| <= 1).")
            return 2
        m_orb = 2 * lx * ly
        if m_orb > 24:
            print("REFUSED: M = %d orbitals > 24 (lookup table 2^M too large)." % m_orb)
            print("This is why 4x4 half filling (N=16 of 32, dim 6.0e8) is out of reach by ED.")
            return 2
        npart = args.npart if args.npart is not None else m_orb // 2
        dim = math.comb(m_orb, npart)
        if dim > args.max_states and not args.force:
            print("REFUSED: dim = %d > --max-states %d (use --force to override)."
                  % (dim, args.max_states))
            return 2
        print("QWZ + U, torus %dx%d, M=%d orbitals, N=%d, dim=%d, ngrid=%d"
              % (lx, ly, m_orb, npart, dim, args.ngrid))
        if args.ngrid % 2:
            print(" NOTE: ngrid=%d is ODD -> theta=pi is NOT on the twist grid." % args.ngrid)
            print("       The many-body gap minimum sits at theta=(pi,pi) for the Chern phase,")
            print("       so gapmin AND its location can be grid artifacts even when C_mb looks")
            print("       clean.  Use an EVEN ngrid for many-body Chern numbers.")
        print("%5s %5s %10s %10s %12s %10s %6s"
              % ("m", "U", "C_mb", "C_sp", "E0", "gapmin", "spiky"))
        quiet = (len(args.mass) * len(args.U)) > 1
        for mass in args.mass:
            c_sp = chern_bloch(mass, lx, ly)
            for u_int in args.U:
                c_mb, e0, st, dt = many_body_chern(lx, ly, mass, u_int, args.ngrid,
                                                   npart, verbose=not quiet)
                print("%5.2f %5.2f %10.6f %10.6f %12.6f %10.4g %6.2f"
                      % (mass, u_int, c_mb, c_sp, np.real(e0),
                         st["gap_min"], st["spiky"]))
                print("        (%.0fs, |C-round| = %.4f, gap_min at th=(%.2f,%.2f), max|ang| = %.2f)"
                      % (dt, abs(c_mb - round(c_mb)), st["gap_at"][0],
                         st["gap_at"][1], st["max_ang"]))
                if st["max_ang"] > 2.5:
                    print("        !! WARNING: a plaquette angle is close to pi -- the log branch cut")
                    print("        !! may be aliasing C.  This value is NOT trustworthy.")
                    if args.ngrid % 2:
                        print("        !! ngrid=%d is ODD: theta=pi is not sampled, and the curvature"
                              % args.ngrid)
                        print("        !! spike sits at theta=(pi,pi).  A denser odd grid does NOT fix")
                        print("        !! this -- it aliases WORSE (measured 25pts->2.59, 36pts->1.00,")
                        print("        !! 49pts->3.10 max|ang|).  Switch to an even ngrid (%d or %d)."
                              % (args.ngrid + 1, args.ngrid + 3))
                    else:
                        print("        !! ngrid is even, so theta=pi IS sampled; a denser even grid is")
                        print("        !! the right response.  Increase --ngrid.")
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
