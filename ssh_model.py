"""
SSH Model with Hubbard & Extended Hubbard — Exact Diagonalization (QuSpin)
============================================================================
Implements the SSH model with onsite Hubbard U and nearest-neighbor V:

    H = - Σ t_i (c†_{i,σ} c_{i+1,σ} + h.c.)
        + U Σ n_{i,↑} n_{i,↓}
        + V Σ n_i n_{i+1}

with alternating hopping t_i = t1 (i even) or t2 (i odd),
open boundary conditions (OBC), and half-filling (N_up = N_down = L/2).

Outputs:
    - Ground state energy
    - Eigenvalue spectrum (lowest n_eig eigenvalues)
    - Single-particle density matrix ⟨c†_i c_j⟩
    - Entanglement spectrum (Schmidt decomposition at middle cut)
    - Double occupancy ⟨n_{i↑} n_{i↓}⟩

Also contains a dataset generator that sweeps t1, t2, U (and optionally V).
"""

import os
import sys
import time
import numpy as np
from itertools import product

# ── QuSpin imports ──────────────────────────────────────────────────
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "16"

try:
    from quspin.operators import hamiltonian
    from quspin.basis import spinful_fermion_basis_1d
    _HAS_QUSPIN = True
except ImportError:
    _HAS_QUSPIN = False
    msg = (
        "QuSpin is not installed. Install it via:\n"
        "  pip install quspin\n"
        "or use a fallback with dense NumPy diagonalization "
        "(small L only)."
    )
    raise ImportError(msg)


# ══════════════════════════════════════════════════════════════════════
#  SSH Model Class
# ══════════════════════════════════════════════════════════════════════

class SSHModel:
    """SSH-Hubbard model on a 1D chain with OBC at half-filling.

    Parameters
    ----------
    L : int
        Number of sites (must be even).
    t1 : float
        Hopping on odd bonds (0-1, 2-3, …).
    t2 : float
        Hopping on even bonds (1-2, 3-4, …).
    U : float
        On-site Hubbard interaction strength.
    V : float
        Nearest-neighbour Coulomb repulsion.
    Delta : float
        On-site **staggered** potential,  H_Δ = Δ Σ_i (−1)^i n_i.
        This breaks chiral symmetry (it is a σ_z mass term in the Bloch
        Hamiltonian) and therefore destroys the winding-number protection
        of the SSH phase.  Δ ≠ 0 is what makes the topological boundary
        *move* — the intended chiral-symmetry-breaking probe.
    mu : float
        On-site **uniform** chemical potential,  H_μ = μ Σ_i n_i.
        ⚠ At fixed half-filling in the canonical ensemble this is a
        *spectator* parameter: it shifts every many-body level by exactly
        μ·N with N = L fixed, so the ground-state **vector** — and hence
        every observable derived from it (correlation matrix, entanglement
        spectrum, double occupancy, staggered charge/magnetization, bond
        alternation, Berry phase) — is **exactly μ-independent**.
        It is kept for model completeness and for grand-canonical or
        fixed-filling-fraction extensions (where it does matter); a μ sweep
        at fixed half-filling produces a grid of identical values.
    DeltaU : float
        On-site **staggered** Hubbard interaction,  H_ΔU = ΔU Σ_i (−1)^i
        n_{i↑} n_{i↓}.  This modulates the *interaction* strength
        site-by-site (strong on one sublattice, weak on the other) — the
        interaction analogue of Δ.  Unlike μ it is NOT a spectator: it
        changes the many-body wave function, and unlike Δ it preserves the
        single-particle chiral symmetry while breaking the sublattice
        symmetry of the *interacting* problem.  Useful as an independent
        knob that reshuffles correlation (Mottness) without moving the
        non-interacting band structure.
    hoppings : array_like or None
        ★ **Arbitrary bond amplitudes**, length ``L-1``, bond ``i`` joining
        sites ``i`` and ``i+1``.  When given, it **replaces** the
        alternating ``t1/t2`` pattern entirely (``t1``/``t2`` are then used
        only as nominal labels).  This is what makes the **quasi-periodic
        (Aubry–André) hopping modulation** reachable:

            H = -v Σ_n (a†_n b_n + h.c.) - Σ_n w_n (b†_n a_{n+1} + h.c.)
            w_n = w (1 + λ cos(2π α n + φ)),   v uniform

        with site convention ``2n → a_n``, ``2n+1 → b_n``, so
        ``hoppings[2n] = v`` (intra-cell) and ``hoppings[2n+1] = w_n``
        (inter-cell).  Use :meth:`from_quasiperiodic` instead of building
        this by hand.  ⚠ With quasi-periodic hopping the crystalline
        **winding number is undefined** — :meth:`compute_winding_number`
        raises rather than returning a meaningless 0/1.
    """

    def __init__(self, L, t1, t2, U, V=0.0, Delta=0.0, mu=0.0, DeltaU=0.0,
                 hoppings=None):
        if L % 2 != 0:
            raise ValueError("L must be even for half-filling.")
        self.L = L
        self.t1 = t1
        self.t2 = t2
        self.U = U
        self.V = V
        self.Delta = Delta
        self.mu = mu
        self.DeltaU = DeltaU

        # ★ arbitrary / quasi-periodic bond amplitudes (length L-1)
        if hoppings is None:
            self.hoppings = None
        else:
            hop = np.asarray(hoppings, dtype=np.float64).ravel()
            if hop.size != L - 1:
                raise ValueError(
                    f"hoppings must have length L-1 = {L - 1}; got {hop.size}")
            if np.any(hop <= 0):
                raise ValueError(
                    "hoppings must be strictly positive (a zero/negative bond "
                    "cuts the chain and makes the model non-adiabatic).")
            self.hoppings = hop
        self.qp = None          # filled in by from_quasiperiodic()

        # caches (cleared on parameter change if needed — here immutable)
        self._basis = None
        self._H = None
        self._corr_ops = None  # list of (op_up, op_down) per (i, j)
        self._phase_factors = None  # for Resta polarization
        self._delta_n_sq_op = None  # (δn)² operator cache
        self._stag_mag_sq_op = None  # staggered m_s² operator cache

    # ── helper ───────────────────────────────────────────────────────

    def _hopping_amplitudes(self):
        """Bond amplitudes for the **open** chain, length ``L-1``.

        Alternating ``t1`` (intra-cell, bond ``2n``) / ``t2`` (inter-cell,
        bond ``2n+1``) unless an explicit ``hoppings`` array was supplied.
        """
        if self.hoppings is not None:
            return list(self.hoppings)
        return [self.t1 if i % 2 == 0 else self.t2 for i in range(self.L - 1)]

    def _tbc_hopping_amplitudes(self):
        """Bond amplitudes **including** the periodic boundary bond, length ``L``.

        Bond ``L-1`` wraps site ``L-1`` back to site ``0``.  For the uniform
        SSH chain this is ``t2`` (the inter-cell bond, since ``L`` is even);
        for a quasi-periodic chain it is ``w_{N_cell-1}``, the *next* value
        of the modulation sequence — exactly what makes the ring a genuine
        continuation of the sequence rather than a seam.
        """
        if self.hoppings is None:
            return [self.t1 if i % 2 == 0 else self.t2 for i in range(self.L)]
        if self.qp is not None:
            bdry = self.qp["w_boundary"]
        else:
            bdry = float(self.hoppings[-1])
        return list(self.hoppings) + [bdry]

    @classmethod
    def from_quasiperiodic(cls, L, v, w, lam, alpha, phi=0.0, U=0.0, **kwargs):
        """★ **Off-diagonal Aubry–André SSH** (v22/v23 main line).

        ``H = -v Σ_n (a†_n b_n + h.c.) - Σ_n w_n (b†_n a_{n+1} + h.c.)``
        with ``w_n = w (1 + λ cos(2π α n + φ))`` and **v uniform**.

        Parameters
        ----------
        L : int
            Number of sites (even).  ``L/2`` unit cells.
        v : float
            Uniform intra-cell hopping (``t1`` slot).
        w : float
            Mean inter-cell hopping (``t2`` slot).
        lam : float
            Modulation strength λ ∈ [0, 1).  ⚠ keep ``λ ≤ 0.99``: at the
            golden ratio ``1 + λcos(2παn)`` can get as small as ~1e-9
            (three-distance theorem) and the transfer matrix becomes
            ill-conditioned.
        alpha : float
            Irrational (or rational, as a control) modulation frequency.
        phi : float
            Phase.  The *topological* boundary is φ-independent; the
            *localization* boundary is not necessarily.
        U : float
            Hubbard interaction (Tier 2 needs U ≠ 0).

        Returns
        -------
        SSHModel
        """
        if L % 2 != 0:
            raise ValueError("L must be even.")
        if not (0.0 <= lam < 1.0):
            raise ValueError(f"lam must be in [0, 1); got {lam}")
        ncell = L // 2
        idx = np.arange(ncell + 1)
        wn = w * (1.0 + lam * np.cos(2.0 * np.pi * alpha * idx + phi))
        hop = np.empty(L - 1, dtype=np.float64)
        for i in range(L - 1):
            hop[i] = v if i % 2 == 0 else wn[(i - 1) // 2]
        m = cls(L, v, w, U, hoppings=hop, **kwargs)
        # Bond L-1 closes the ring: it continues the modulation sequence with
        # its *next* value w_{N_cell-1} (see _tbc_hopping_amplitudes docstring).
        # Was wn[ncell] (= w_0 again) until 2026-10-12, which put a seam on the
        # ring.  wn has ncell+1 entries, so index ncell-1 is the next one.
        m.qp = dict(v=float(v), w=float(w), lam=float(lam), alpha=float(alpha),
                    phi=float(phi), w_boundary=float(wn[ncell - 1]))
        return m

    def geometric_mean_w(self):
        """``GM(w_n)`` over the inter-cell bonds actually present (OBC chain).

        Closed-form topological criterion: edge zero modes exist ⇔
        ``GM(w_n) > v``.  For ``w_n = w(1+λcos(2παn+φ))`` in the
        thermodynamic limit this is ``w(1+√(1−λ²))/2``, **φ-independent**.
        """
        t = np.asarray(self._hopping_amplitudes(), dtype=np.float64)
        inter = t[1::2]                      # bonds 1, 3, 5, … (inter-cell)
        if inter.size == 0:
            return float("nan")
        return float(np.exp(np.log(inter).mean()))

    def _build_basis(self):
        """Half-filled (N_up = N_down = L/2) spinful-fermion basis."""
        N_up = self.L // 2
        N_down = self.L // 2
        self._basis = spinful_fermion_basis_1d(self.L, Nf=(N_up, N_down))
        return self._basis

    # ── Hamiltonian ──────────────────────────────────────────────────

    def build_hamiltonian(self):
        """Construct the SSH-Hubbard Hamiltonian.

        Returns
        -------
        H : quspin.operators.hamiltonian
        """
        if self._basis is None:
            self._build_basis()

        t = self._hopping_amplitudes()

        # Hopping: right (i → i+1) and left (i+1 → i)
        hop_right = [[t[i], i, i + 1] for i in range(self.L - 1)]
        hop_left  = [[t[i], i + 1, i] for i in range(self.L - 1)]

        # Hubbard U on every site: U * n_{i,↑} n_{i,↓}
        U_term = [[self.U, i, i] for i in range(self.L)]

        static = [
            # spin-up hopping:  c†_{↑,i} c_{↑,j}
            ["+-|", hop_right],
            ["+-|", hop_left],
            # spin-down hopping:  c†_{↓,i} c_{↓,j}
            ["|+-", hop_right],
            ["|+-", hop_left],
            # Hubbard interaction:  n_{↑,i} n_{↓,i}
            ["n|n", U_term],
        ]

        # Nearest-neighbour Coulomb repulsion:  V * n_i * n_{i+1}
        #   n_i n_{i+1} = (n_{↑,i}+n_{↓,i})(n_{↑,i+1}+n_{↓,i+1})
        #   expands to 4 static-list entries per bond
        if self.V != 0.0:
            V_list = [[self.V, i, i + 1] for i in range(self.L - 1)]
            V_rev  = [[self.V, i + 1, i] for i in range(self.L - 1)]
            static.extend([
                ["nn|", V_list],   # n_{↑,i} n_{↑,i+1}
                ["n|n", V_list],   # n_{↑,i} n_{↓,i+1}
                ["n|n", V_rev],    # n_{↓,i} n_{↑,i+1}
                ["|nn", V_list],   # n_{↓,i} n_{↓,i+1}
            ])

        # On-site staggered potential:  Δ Σ_i (−1)^i (n_{↑,i} + n_{↓,i})
        #   = Δ Σ_i (−1)^i n_{↑,i}  +  Δ Σ_i (−1)^i n_{↓,i}
        # Diagonal, one entry per spin species per site.
        if self.Delta != 0.0:
            D_list = [[self.Delta * ((-1) ** i), i] for i in range(self.L)]
            static.extend([
                ["n|", D_list],    # spin-up  : n_{↑,i}
                ["|n", D_list],    # spin-down: n_{↓,i}
            ])

        # On-site uniform chemical potential:  μ Σ_i (n_{↑,i} + n_{↓,i})
        # (spectator at fixed half-filling — see the class docstring)
        if self.mu != 0.0:
            mu_list = [[self.mu, i] for i in range(self.L)]
            static.extend([
                ["n|", mu_list],
                ["|n", mu_list],
            ])

        # On-site staggered Hubbard interaction:  ΔU Σ_i (−1)^i n_{↑,i} n_{↓,i}
        # Modulates the interaction strength by sublattice (NOT a spectator).
        if self.DeltaU != 0.0:
            DU_list = [[self.DeltaU * ((-1) ** i), i, i] for i in range(self.L)]
            static.extend([
                ["n|n", DU_list],   # n_{↑,i} n_{↓,i}
            ])

        self._H = hamiltonian(
            static, [],
            basis=self._basis,
            dtype=np.float64,
            check_herm=False,
            check_symm=False,
            check_pcon=False,
        )
        return self._H

    # ── Diagonalisation ──────────────────────────────────────────────

    def diagonalise(self, k=None):
        """Diagonalise the Hamiltonian.

        Parameters
        ----------
        k : int or None
            Number of lowest eigenpairs to compute.
            If None, full diagonalisation (eigh).

        Returns
        -------
        eigvals : ndarray, shape (k,) or (Ns,)
        eigvecs : ndarray, shape (Ns, k) or (Ns, Ns)
        """
        if self._H is None:
            self.build_hamiltonian()

        if k is None:
            eigvals, eigvecs = self._H.eigh()
        else:
            k_use = min(k, self._basis.Ns)
            try:
                eigvals, eigvecs = self._H.eigsh(k=k_use, which="SA")
            except Exception:
                # Sparse solver may fail on highly degenerate Hamiltonians
                # (e.g. t1 ~ t2 ~ 0). Fall back to full diagonalization.
                eigvals_full, eigvecs_full = self._H.eigh()
                idx = np.argsort(eigvals_full)
                eigvals = eigvals_full[idx[:k_use]]
                eigvecs = eigvecs_full[:, idx[:k_use]]
            # eigsh does not guarantee sorted order
            idx = np.argsort(eigvals)
            eigvals = eigvals[idx]
            eigvecs = eigvecs[:, idx]

        return eigvals, eigvecs

    # ── Observables ──────────────────────────────────────────────────

    def get_ground_state(self):
        """Return (ground_state_energy, ground_state_vector)."""
        eigvals, eigvecs = self.diagonalise(k=1)
        return float(eigvals[0]), eigvecs[:, 0]

    def get_spectrum(self, n_eig=20):
        """Return lowest n_eig eigenvalues."""
        eigvals, _ = self.diagonalise(k=n_eig)
        return eigvals

    def _build_corr_ops(self):
        """Pre-build all correlation operators c†_{σ,i} c_{σ,j}.

        These are independent of t1, t2, U (basis only), so they are
        cached once and reused.
        """
        if self._corr_ops is not None:
            return self._corr_ops

        if self._basis is None:
            self._build_basis()

        ops = [[None for _ in range(self.L)] for _ in range(self.L)]
        for i in range(self.L):
            for j in range(self.L):
                # c†_{↑,i} c_{↑,j}
                op_up = hamiltonian(
                    [["+-|", [[1.0, i, j]]]], [],
                    basis=self._basis,
                    dtype=np.float64,
                    check_herm=False,
                    check_symm=False,
                    check_pcon=False,
                )
                # c†_{↓,i} c_{↓,j}
                op_down = hamiltonian(
                    [["|+-", [[1.0, i, j]]]], [],
                    basis=self._basis,
                    dtype=np.float64,
                    check_herm=False,
                    check_symm=False,
                    check_pcon=False,
                )
                ops[i][j] = (op_up, op_down)

        self._corr_ops = ops
        return ops

    def get_correlation_matrix(self, gs=None):
        """Compute single-particle density matrix ρ_{ij} = ⟨c†_i c_j⟩.

        Parameters
        ----------
        gs : ndarray or None
            Ground-state vector.  If None, it is computed.

        Returns
        -------
        corr : ndarray, shape (L, L)
            ρ_{ij} = ⟨c†_{↑,i} c_{↑,j}⟩ + ⟨c†_{↓,i} c_{↓,j}⟩.
        energy : float
            Ground-state energy (returned for convenience).
        """
        if gs is None:
            energy, gs = self.get_ground_state()
        else:
            energy = None

        ops = self._build_corr_ops()
        corr = np.zeros((self.L, self.L), dtype=np.float64)

        for i in range(self.L):
            for j in range(self.L):
                op_up, op_down = ops[i][j]
                val = op_up.expt_value(gs) + op_down.expt_value(gs)
                corr[i, j] = val.real  # imaginary part is numerical noise

        return corr, energy

    def get_staggered_charge_density(self, corr_matrix=None, gs=None):
        """Staggered charge density  δn = 1/L Σ_i (-1)^i ⟨n_i⟩.

        ⟨n_i⟩ = ⟨c†_{i↑}c_{i↑} + c†_{i↓}c_{i↓}⟩ = diag(ρ).

        Parameters
        ----------
        corr_matrix : ndarray (L, L) or None
            Single-particle density matrix.  Computed if not given.
        gs : ndarray or None
            Ground-state vector (used if corr_matrix is not given).

        Returns
        -------
        delta_n : float
        """
        if corr_matrix is None:
            corr_matrix, _ = self.get_correlation_matrix(gs)
        n_i = np.diag(corr_matrix).real
        sgn = np.array([(-1) ** i for i in range(self.L)])
        return float(np.sum(sgn * n_i)) / self.L

    def get_bond_order_alternation(self, corr_matrix=None, gs=None):
        """Bond-order alternation  δB = 1/(L-1) Σ_i (-1)^i B_i.

        B_i = ⟨c†_i c_{i+1} + c†_{i+1} c_i⟩ = 2 Re(ρ[i, i+1]).

        Positive δB → odd bonds stronger; negative → even bonds stronger.
        The magnitude |δB| is the alternation strength.

        Parameters
        ----------
        corr_matrix : ndarray (L, L) or None
        gs : ndarray or None

        Returns
        -------
        delta_B : float
        """
        if corr_matrix is None:
            corr_matrix, _ = self.get_correlation_matrix(gs)
        B = np.array([2.0 * corr_matrix[i, i + 1].real
                      for i in range(self.L - 1)])
        sgn = np.array([(-1) ** i for i in range(self.L - 1)])
        return float(np.sum(sgn * B)) / (self.L - 1)

    def get_double_occupancy(self, gs=None):
        """Compute double occupancy D_i = ⟨n_{i↑} n_{i↓}⟩ at each site.

        Parameters
        ----------
        gs : ndarray or None
            Ground-state vector.  If None, it is computed.

        Returns
        -------
        D : ndarray, shape (L,)
            Double occupancy per site.
        """
        if gs is None:
            _, gs = self.get_ground_state()

        if self._basis is None:
            self._build_basis()

        D = np.zeros(self.L)
        for i in range(self.L):
            op = hamiltonian(
                [["n|n", [[1.0, i, i]]]], [],
                basis=self._basis,
                dtype=np.float64,
                check_herm=False,
                check_symm=False,
                check_pcon=False,
            )
            D[i] = op.expt_value(gs).real

        return D

    # ── (δn)² operator ───────────────────────────────────────────────

    def _build_delta_n_sq_op(self):
        """Build and cache operator for (δn)² = (1/L²) Σᵢⱼ (-1)ⁱ⁺ʲ nᵢ nⱼ.

        nᵢ = nᵢ↑ + nᵢ↓, so the product expands to 4 spin terms.
        """
        if self._delta_n_sq_op is not None:
            return self._delta_n_sq_op
        if self._basis is None:
            self._build_basis()

        L = self.L
        nn_up = []    # (coeff, i, j) for n↑_i n↑_j
        n_up_dn = []  # (coeff, i, j) for n↑_i n↓_j
        n_dn_up = []  # (coeff, i, j) for n↓_i n↑_j  = n↑_j n↓_i
        nn_dn = []    # (coeff, i, j) for n↓_i n↓_j

        for i in range(L):
            for j in range(L):
                coeff = (-1.0) ** (i + j) / (L * L)
                if abs(coeff) < 1e-15:
                    continue
                entry = [coeff, i, j]
                nn_up.append(entry)
                n_up_dn.append(entry)
                # n↓_i n↑_j = n↑_j n↓_i  → same coeff with swapped sites
                n_dn_up.append([coeff, j, i])
                nn_dn.append(entry)

        static = [
            ["nn|", nn_up],      # Σ n↑_i n↑_j
            ["n|n", n_up_dn],    # Σ n↑_i n↓_j
            ["n|n", n_dn_up],    # Σ n↓_i n↑_j  (= n↑_j n↓_i)
            ["|nn", nn_dn],      # Σ n↓_i n↓_j
        ]

        self._delta_n_sq_op = hamiltonian(
            static, [],
            basis=self._basis,
            dtype=np.float64,
            check_herm=False,
            check_symm=False,
            check_pcon=False,
        )
        return self._delta_n_sq_op

    def get_staggered_charge_squared(self, gs=None):
        """⟨(δn)²⟩ = (1/L²) Σᵢⱼ (-1)ⁱ⁺ʲ ⟨nᵢ nⱼ⟩.

        Computed directly as the expectation of a product operator,
        so it's exact (no Wick factorisation).
        """
        if gs is None:
            _, gs = self.get_ground_state()
        op = self._build_delta_n_sq_op()
        return float(op.expt_value(gs).real)

    # ── Staggered magnetization squared  ⟨m_s²⟩ ──────────────────────

    def _build_staggered_mag_sq_op(self):
        """Build and cache operator for ⟨m_s²⟩.

        m_s = (1/L) Σᵢ (-1)ⁱ Sᶻᵢ
        Sᶻᵢ = (1/2)(nᵢ↑ - nᵢ↓)

        So m_s² = 1/(4L²) Σᵢⱼ (-1)ⁱ⁺ʲ (nᵢ↑ - nᵢ↓)(nⱼ↑ - nⱼ↓)
               = 1/(4L²) Σᵢⱼ (-1)ⁱ⁺ʲ (n↑_i n↑_j - n↑_i n↓_j - n↓_i n↑_j + n↓_i n↓_j)
        """
        if self._stag_mag_sq_op is not None:
            return self._stag_mag_sq_op
        if self._basis is None:
            self._build_basis()

        L = self.L
        pref = 1.0 / (4.0 * L * L)

        nn_up = []    # +n↑_i n↑_j
        n_up_dn = []  # -n↑_i n↓_j
        n_dn_up = []  # -n↓_i n↑_j  (= -n↑_j n↓_i)
        nn_dn = []    # +n↓_i n↓_j

        for i in range(L):
            for j in range(L):
                sgn = (-1.0) ** (i + j) * pref
                if abs(sgn) < 1e-15:
                    continue
                nn_up.append([+sgn, i, j])
                n_up_dn.append([-sgn, i, j])    # minus sign for cross term
                n_dn_up.append([-sgn, j, i])    # minus sign, swapped
                nn_dn.append([+sgn, i, j])

        static = [
            ["nn|", nn_up],
            ["n|n", n_up_dn],
            ["n|n", n_dn_up],
            ["|nn", nn_dn],
        ]

        self._stag_mag_sq_op = hamiltonian(
            static, [],
            basis=self._basis,
            dtype=np.float64,
            check_herm=False,
            check_symm=False,
            check_pcon=False,
        )
        return self._stag_mag_sq_op

    def get_staggered_magnetization_squared(self, gs=None):
        """⟨m_s²⟩ where m_s = (1/L) Σᵢ (-1)ⁱ Sᶻᵢ.

        SDW indicator: > 0 means AFM correlations (Mott/SDW phase),
        ≈ 0 in CDW phase (spin singlets).
        """
        if gs is None:
            _, gs = self.get_ground_state()
        op = self._build_staggered_mag_sq_op()
        return float(op.expt_value(gs).real)

    def get_entanglement_spectrum(self, gs, half=None, n_max=20):
        """Entanglement spectrum via Schmidt decomposition at the middle cut.

        Splits the chain into left (sites 0 … half-1) and right
        (sites half … L-1), builds the Schmidt matrix Ψ_{αβ} from the
        ground-state coefficients, and SVD-decomposes it.  Returns the
        eigenvalues of the left reduced density matrix (λ_α²) and the
        entanglement energies ε_α = -ln(λ_α²).

        Parameters
        ----------
        gs : ndarray, shape (Ns,)
            Ground-state vector.
        half : int or None
            Cut position.  Default L//2.
        n_max : int
            Max number of entanglement levels to return.

        Returns
        -------
        schmidt_sq : ndarray, shape (n_svd,)
            λ_α²  — eigenvalues of ρ_L (sorted descending).
        ent_energies : ndarray, shape (n_svd,)
            ε_α = -ln(λ_α²)  (sorted ascending).
        """
        L = self.L
        if half is None:
            half = L // 2

        # ── Encoding: QuSpin spinful_fermion_basis_1d packs
        #    bits  0 … L-1  = spin-up   sites 0 … L-1
        #    bits  L … 2L-1 = spin-down  sites 0 … L-1
        mask_left  = (1 << half) - 1
        mask_right = ((1 << (L - half)) - 1) << half

        dim_left  = 1 << (2 * half)        # 2^(2*half)  — left  index range
        dim_right = 1 << (2 * (L - half))  # 2^(2*(L-half)) — right index range

        psi_mat = np.zeros((dim_left, dim_right), dtype=np.float64)

        for i, s in enumerate(self._basis.states):
            s = int(s)
            # left half
            up_L  = (s       & mask_left)
            dn_L  = (s >> L & mask_left)
            idx_L = (up_L << half) | dn_L
            # right half
            up_R  = (s       & mask_right) >> half
            dn_R  = (s >> L & mask_right) >> half
            idx_R = (up_R << (L - half)) | dn_R

            psi_mat[idx_L, idx_R] = gs[i]

        # SVD
        _, S, _ = np.linalg.svd(psi_mat, full_matrices=False)

        # Drop numerical zeros
        tol = 1e-14
        S = S[S > tol]

        # λ²  and  ε = -ln(λ²)
        S2 = S ** 2
        ent = -np.log(S2)

        # Pad / truncate to n_max
        n = min(len(S2), n_max)
        out_s2 = np.zeros(n_max)
        out_ent = np.zeros(n_max)
        out_s2[:n] = S2[:n]
        out_ent[:n] = ent[:n]
        return out_s2, out_ent

    # ── Twisted boundary condition Hamiltonian ─────────────────────────

    def build_tbc_hamiltonian(self, theta, spin="both"):
        """Build Hamiltonian with twisted periodic boundary condition.

        The boundary condition c_{i+L} = e^{iθ} c_i is implemented as a
        Peierls phase on the bond connecting site L-1 back to site 0:

            H_boundary = -t_{L-1} ( e^{iθ} c†_{L-1,σ} c_{0,σ} + h.c. )

        Returns a NEW Hamiltonian object — does NOT modify self._H.

        Parameters
        ----------
        theta : float
            Twist angle (magnetic flux through the ring).
        spin : {"both", "up", "down"}
            ★ 2026-11-03 新增。默认 "both" = 两个自旋都拧（= 原来的行为；半满 SU(2)
            下总 Berry 相恒为 0，见 compute_mb_zak_phase 的警告，所以那个函数不能用）。
            "up" / "down" = **只给一个自旋加扭相**，另一个自旋仍按普通 PBC 闭合。
            这是 Z2 不变量需要的口径：γ_↑ = 2π P_↑，P_↑ ∈ {0, 1/2} ⇒ γ ∈ {0, π}。
            U=0 时它应当精确退回单粒子 Zak 相（v29 审计：λ_topo 处精确翻转、
            四个尺寸翻转点相同）—— 这就是验证闸门。

        Returns
        -------
        H : quspin.operators.hamiltonian
            Complex Hermitian Hamiltonian (dtype=complex128).
        """
        if self._basis is None:
            self._build_basis()

        L = self.L
        # Hopping amplitude for each bond (including the PBC boundary bond)
        t = self._tbc_hopping_amplitudes()

        # ── 普通闭合环（无扭相）：OBC 键 + 平的边界键 ────────────────
        ref_right = [[t[i], i, i + 1] for i in range(L - 1)]
        ref_left  = [[t[i], i + 1, i] for i in range(L - 1)]
        ref_right.append([t[L - 1], L - 1, 0])
        ref_left.append([t[L - 1], 0, L - 1])

        # ── 扭相环（边界键带 e^{±iθ}）───────────────────────────────
        tw_right = [[t[i], i, i + 1] for i in range(L - 1)]
        tw_left  = [[t[i], i + 1, i] for i in range(L - 1)]
        tw_right.append([t[L - 1] * np.exp(1j * theta), L - 1, 0])
        tw_left.append([t[L - 1] * np.exp(-1j * theta), 0, L - 1])

        # ── 按 spin 选择哪一支被扭（另一支照常闭合）──────────────────
        if spin == "both":
            up_right, up_left = tw_right, tw_left
            dn_right, dn_left = tw_right, tw_left
        elif spin == "up":
            up_right, up_left = tw_right, tw_left
            dn_right, dn_left = ref_right, ref_left
        elif spin == "down":
            up_right, up_left = ref_right, ref_left
            dn_right, dn_left = tw_right, tw_left
        else:
            raise ValueError(f"spin must be 'both'|'up'|'down', got {spin!r}")

        # ── Hubbard U ─────────────────────────────────────────────────
        U_term = [[self.U, i, i] for i in range(L)]

        static = [
            ["+-|", up_right],       # c†_{↑,i} c_{↑,j}
            ["+-|", up_left],
            ["|+-", dn_right],       # c†_{↓,i} c_{↓,j}
            ["|+-", dn_left],
            ["n|n", U_term],         # U n↑_i n↓_i
        ]

        # ── Nearest-neighbour V ──────────────────────────────────────
        if self.V != 0.0:
            V_bulk = [[self.V, i, i + 1] for i in range(L - 1)]
            V_bdry = [[self.V, L - 1, 0]]
            V_all = V_bulk + V_bdry

            V_bulk_rev = [[self.V, i + 1, i] for i in range(L - 1)]
            V_bdry_rev = [[self.V, 0, L - 1]]
            V_rev_all = V_bulk_rev + V_bdry_rev

            static.extend([
                ["nn|", V_all],        # n↑_i n↑_{i+1}
                ["n|n", V_all],        # n↑_i n↓_{i+1}
                ["n|n", V_rev_all],    # n↓_i n↑_{i+1}
                ["|nn", V_all],        # n↓_i n↓_{i+1}
            ])

        H = hamiltonian(
            static, [],
            basis=self._basis,
            dtype=np.complex128,
            check_herm=False,
            check_symm=False,
            check_pcon=False,
        )
        return H

    # ── Single-particle Zak phase (spinless, non-interacting) ────────

    def compute_sp_zak_phase(self, n_theta=61, verbose=False):
        """Single-particle Zak phase via twisted boundary conditions.

        This works with an effectively **spinless** fermion chain —
        the L×L single-particle hopping matrix with TBC is diagonalised,
        the lowest L/2 single-particle states are filled (Slater determinant),
        and the Berry phase of the Slater determinant is computed.

        For U=0 (non-interacting), this is EXACT and equals π·W (mod 2π):
            γ ≈ 0   → trivial phase
            γ ≈ π   → topological phase

        For U>0, this neglects interactions and is an approximation,
        but the result should remain quantised at 0/π as long as the
        many-body gap stays open.

        Why not the full many-body Zak phase (with spin)?
        — For SU(2)-symmetric spinful fermions at half-filling, the total
          many-body Berry phase is ALWAYS 0 (mod 2π) because both spin
          species contribute π (topological) + π (topological) = 2π ≡ 0.
          The total Zak phase ≠ topological invariant in this case.
          The correct many-body invariant is the Z₂ charge Berry phase,
          which equals the single-particle Zak phase computed here.

        Parameters
        ----------
        n_theta : int
            Number of θ points in [0, 2π).
            Recommended: 61+ for accuracy near critical point.
        verbose : bool
            Print progress.

        Returns
        -------
        gamma : float
            Zak phase in radians, wrapped to [0, 2π).
        info : dict
            'overlap_min', 'n_theta', 'mode'
        """
        L = self.L
        theta_vals = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)

        # Hopping amplitudes for all bonds (incl. boundary bond)
        t = self._tbc_hopping_amplitudes()

        occ_list = []  # list of (L, L/2) occupied eigenvector sets
        gaps = []

        for i_th, theta in enumerate(theta_vals):
            if verbose and (i_th % max(1, n_theta // 5) == 0):
                print(f"  SP TBC θ [{i_th+1}/{n_theta}]  θ={theta:.4f}")

            # L×L single-particle hopping matrix with TBC
            H_sp = np.zeros((L, L), dtype=np.complex128)
            for i in range(L - 1):
                H_sp[i, i + 1] = -t[i]
                H_sp[i + 1, i] = -t[i]
            # PBC boundary bond with Peierls phase
            H_sp[L - 1, 0] = -t[L - 1] * np.exp(1j * theta)
            H_sp[0, L - 1] = -t[L - 1] * np.exp(-1j * theta)

            eigvals, eigvecs = np.linalg.eigh(H_sp)
            # Fill lowest L/2 states (half-filling, one spin species)
            occ = eigvecs[:, : L // 2]  # (L, N_occ)
            occ_list.append(occ)

            if L // 2 < L:
                gaps.append(eigvals[L // 2] - eigvals[L // 2 - 1])

        # ── Many-body Berry phase of the Slater determinant ──────────
        prod = 1.0 + 0.0j
        for n in range(n_theta):
            n_next = (n + 1) % n_theta
            # Overlap of two Slater determinants = det(Ψⁿ† Ψⁿ⁺¹)
            S = occ_list[n].T.conj() @ occ_list[n_next]
            ov = np.linalg.det(S)
            prod *= ov

        gamma = -np.angle(prod)  # result in [-π, π)
        if gamma < 0:
            gamma += 2 * np.pi
        # Snap to {0, π}: the SP Zak phase is quantised to these two
        # values when the single-particle gap is open.  Numerical noise
        # can land trivial at 2π instead of 0 — snap to whichever is
        # closer, with a generous tolerance.
        eps = 1e-5
        gamma_mod = gamma % (2 * np.pi)
        if abs(gamma_mod - np.pi) < eps:
            gamma = np.pi
        elif abs(gamma_mod) < eps or abs(gamma_mod - 2 * np.pi) < eps:
            gamma = 0.0

        min_gap = min(gaps) if gaps else 0.0
        overlap_min = min(abs(np.linalg.det(
            occ_list[n].T.conj() @ occ_list[(n + 1) % n_theta]
        )) for n in range(n_theta))

        if verbose:
            label = "topological" if abs(gamma - np.pi) < 0.5 else "trivial"
            print(f"  → SP Zak phase = {gamma:.6f}  ({label})")
            print(f"  → Min spectral gap = {min_gap:.6f}")
            print(f"  → Min overlap = {overlap_min:.6f}")

        return gamma, {
            'overlap_min': overlap_min,
            'min_gap': min_gap,
            'n_theta': n_theta,
            'mode': 'single_particle',
        }

    # ── Many-body Zak phase via TBC (reference / educational) ───────

    def compute_mb_zak_phase(self, n_theta=21, verbose=False,
                             return_all=False):
        """Many-body Zak phase — NOTE: 0 (mod 2π) for SU(2) systems!

        This computes the total many-body Berry phase of the spinful
        Fock-space ground state under TBC.

        !! WARNING !!
        For SU(2)-symmetric spinful fermions at half-filling, the TOTAL
        many-body Zak phase is ALWAYS 0 (mod 2π), regardless of topology,
        because the two spin copies contribute 2πW = 0 (mod 2π).

        Use compute_sp_zak_phase() (single-particle, spinless) instead
        for a proper 0 / π topological label.

        Kept for reference / educational / debugging purposes only.

        Returns
        -------
        zak_phase : float
            Always ≈ 0 (mod 2π) for SU(2) symmetric half-filled SSH.
        """
        theta_vals = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
        gs_list = []
        energies = np.empty(n_theta)

        for i, theta in enumerate(theta_vals):
            if verbose and (i % max(1, n_theta // 5) == 0):
                print(f"  TBC θ [{i+1}/{n_theta}]  θ={theta:.4f}")

            H = self.build_tbc_hamiltonian(theta)
            dim = self._basis.Ns

            if dim <= 5000:
                mat = H.tocsr().toarray()
                eigvals, eigvecs = np.linalg.eigh(mat)
                gs = eigvecs[:, 0]
                energies[i] = eigvals[0]
                if dim > 1 and (eigvals[1] - eigvals[0]) < 1e-10:
                    import warnings
                    warnings.warn(
                        f"Near-degenerate GS at θ={theta:.4f}, "
                        f"ΔE={eigvals[1]-eigvals[0]:.2e}. "
                        "Zak phase may be ill-defined."
                    )
            else:
                from scipy.sparse.linalg import eigsh
                eigvals, eigvecs = eigsh(H.tocsr(), k=1, which='SA')
                gs = eigvecs[:, 0].ravel()
                energies[i] = eigvals[0]

            gs_list.append(gs)

        prod = 1.0 + 0.0j
        overlaps = np.empty(n_theta, dtype=np.complex128)
        for n in range(n_theta):
            n_next = (n + 1) % n_theta
            ov = np.vdot(gs_list[n], gs_list[n_next])
            overlaps[n] = ov
            prod *= ov

        zak_phase = -np.angle(prod)
        if zak_phase < 0:
            zak_phase += 2 * np.pi

        phase_err = 1.0 - np.min(np.abs(overlaps))

        if verbose:
            print(f"  → Total MB Zak phase = {zak_phase:.6f}  (mod 2π)")
            print(f"  → Overlap drop = {phase_err:.2e}")
            print(f"  ⚠  For SU(2) SSH: total MB Zak phase ≡ 0 (mod 2π).")
            print(f"  → Use compute_sp_zak_phase() for correct 0/π label.")

        if return_all:
            return zak_phase, {
                'energies': energies,
                'overlaps': overlaps,
                'phase_err': phase_err,
            }
        return zak_phase

    # ── Analytic winding number (U=0 reference) ─────────────────────

    def compute_winding_number(self):
        """Winding number for *non-interacting* SSH model (U=0).

        W = 1/(2π) ∮ ∂_k arg[q(k)] dk,
        where q(k) = t₁ + t₂ e^{-ik}.

        This is an exact analytic result — no diagonalisation needed.

        Returns
        -------
        W : int
            Winding number (0 or 1).
        zak_phase : float
            Winding-number Zak phase = π·W (mod 2π).

        Raises
        ------
        ValueError
            If the model was built with an explicit ``hoppings`` array
            (quasi-periodic modulation): a **winding number is not defined**
            for a quasi-periodic chain — there is no compact Brillouin zone
            to wind around.  Use :meth:`geometric_mean_w` together with the
            closed-form criterion ``GM(w_n) > v`` instead.  Raising here is
            deliberate: returning a meaningless 0/1 would silently poison a
            dataset.
        """
        if self.hoppings is not None:
            raise ValueError(
                "winding number is undefined for a quasi-periodic hopping "
                "array; use geometric_mean_w() and the criterion GM(w_n) > v "
                "(see the v22/v23 main line in aa_ssh/README.md)")
        if abs(self.t2) > abs(self.t1):
            W = 1
        else:
            W = 0
        return W, np.pi * W


# ══════════════════════════════════════════════════════════════════════
#  Dataset Generator
# ══════════════════════════════════════════════════════════════════════

def _refined_linspace(vmin, vmax, n, **_):
    """Non-uniform grid denser near the center (arcsine distribution).

    Transforms uniform spacing via arcsin to concentrate points toward
    the middle of [vmin, vmax].  Total point count remains n.
    """
    x = np.linspace(0, 1, n)
    y = 0.5 + np.arcsin(2 * x - 1) / np.pi
    return vmin + (vmax - vmin) * y


def _norm_range(rng, default_start, default_end):
    """Normalize a range spec into ``(start, end, n)`` or ``None``.

    Accepts ``None`` (axis off), ``(start, end)``, or ``(start, end, n)``.
    An axis is treated as **off** when the span is zero (within 1e-12),
    mirroring the historical ``V_range`` behaviour.
    """
    if rng is None:
        return None
    if len(rng) == 2:
        start, end, n = rng[0], rng[1], None
    elif len(rng) == 3:
        start, end, n = rng
    else:
        raise ValueError(f"range must be None, (start, end) or (start, end, n); got {rng!r}")
    if abs(end - start) <= 1e-12:
        return None
    return (float(start), float(end), n)


def _axis_values(rng, n_default, refine):
    """Build the 1-D sample axis for one swept parameter."""
    start, end, n = rng
    n = int(n_default if n is None else n)
    if refine:
        return _refined_linspace(start, end, n)
    return np.linspace(start, end, n)


def _staggered_axis_note(delta_vals, t1_vals, t2_vals):
    """Warnings for the Δ axis vs the accessible (t1, t2) box.

    The bulk gap of the SSH chain with an on-site staggered potential Δ is

        ΔE(k) = 2·sqrt(|t1 + t2·e^{-ik}|² + Δ²)  ≥  2Δ

    so the gap closes only where ``t2 > Δ``, on the band-inversion line

        t1* = sqrt(t2² − Δ²)

    * ``Δ = 0`` → gap closes on the whole ``t1 = t2`` diagonal.
    * ``Δ > 0`` → the transition line is pushed to ``t1* < t2``; the
      non-interacting SSH winding number is no longer the physically
      meaningful invariant, because Δ breaks chiral symmetry.
    * If ``max(t) ≤ Δ`` the gap never closes: every grid point lies in the
      *same* trivial band-insulating phase and there is no boundary to learn.
    """
    notes = []
    if delta_vals is None:
        return notes
    D_min, D_max = float(np.min(delta_vals)), float(np.max(delta_vals))
    t1_max, t2_max = float(np.max(t1_vals)), float(np.max(t2_vals))
    t_hi = max(t1_max, t2_max)
    if D_max > 0 and t_hi <= D_max:
        notes.append(
            f"WARNING Delta_max = {D_max:g} >= max(t) = {t_hi:g}: bulk gap >= 2*Delta > 0 "
            f"everywhere on this grid -> NO gap closing, NO phase boundary. "
            f"Need max(t) > Delta (e.g. Delta <= {0.4*t_hi:.3g}, or extend t above {D_max:g})."
        )
    elif D_max > 0:
        notes.append(
            f"OK Delta in [{D_min:g}, {D_max:g}]: transition line t1* = "
            f"sqrt(t2^2 - Delta^2) lies inside the box for t2 > Delta "
            f"(t2 >~ {D_max:g}); the boundary is expected to MOVE with Delta."
        )
    return notes


def generate_dataset(
    L=6,
    t1_range=(0.25, 4.0),
    t2_range=(0.25, 4.0),
    U_range=(0.0, 4.0),
    V_range=None,
    Delta_range=None,
    mu_range=None,
    DeltaU_range=None,
    n_t1=16,
    n_t2=16,
    n_U=9,
    n_V=11,
    n_Delta=9,
    n_mu=5,
    n_DeltaU=9,
    n_eig_save=20,
    n_theta=41,
    refine_boundary=True,
    compute_labels=True,
    save_path=None,
    verbose=True,
    stream_threshold_gib=1.5,
):
    """Sweep t1, t2, U (and optionally V, Delta, mu) and compute observables.

    Grid order — the LAST swept axis is the fastest-varying.  If ``V_range``
    is active the shape is ``(n_t1, n_t2, n_U, n_V, n_Delta?, n_mu?)``
    (this preserves the historical ``(..., n_U, n_V)`` layout).

    Parameters
    ----------
    L : int
        System size (even).
    t1_range, t2_range : (float, float)
        (min, max) for the two hoppings.
    U_range : (float, float)
        (min, max) for the on-site Hubbard U.
    V_range : None or (float, float) or (float, float, int)
        Nearest-neighbour Coulomb repulsion.  ``None`` or a zero span -> not
        swept (fixed at 0).  A 3-tuple overrides ``n_V``.
    Delta_range : None or (float, float) or (float, float, int)
        On-site **staggered** potential,  H_Delta = Delta * sum_i (-1)^i n_i.
        This is the chiral-symmetry-breaking probe: with Delta != 0 the bulk
        gap closes on ``t1* = sqrt(t2^2 - Delta^2)`` **only for t2 > Delta``,
        so the topological boundary moves and (for t1 > Delta) a real
        interaction-induced transition becomes accessible.
        ``None`` -> not swept (fixed at 0).
    mu_range : None or (float, float) or (float, float, int)
        On-site **uniform** chemical potential,  H_mu = mu * sum_i n_i.
        WARNING: at fixed half-filling in the canonical ensemble this is a
        SPECTATOR — it shifts all levels by mu*N with N = L fixed, so the
        ground-state vector equals the mu = 0 one and EVERY observable in
        this dataset is exactly mu-independent.  Sweeping it produces a grid
        of duplicated values; it is provided for model completeness and for
        future fixed-filling-fraction / grand-canonical extensions.
        ``None`` -> not swept (fixed at 0).
    DeltaU_range : None or (float, float) or (float, float, int)
        On-site **staggered** Hubbard interaction,
        H_ΔU = ΔU * sum_i (-1)^i n_{i↑} n_{i↓} (interaction modulation by
        sublattice).  NOT a spectator — it changes the wave function.
        ``None`` -> not swept (fixed at 0).
    n_t1, n_t2, n_U, n_V, n_Delta, n_mu, n_DeltaU : int
        Default grid sizes per axis (2-tuple ranges use these).
    n_eig_save : int
        Number of lowest eigenvalues stored per point.
    n_theta : int
        Number of theta points for the single-particle Zak phase.
    refine_boundary : bool
        If True, use a non-uniform (arcsine) grid denser near the centre of
        each t range, where the phase boundary sits.
    compute_labels : bool
        If False, skip the single-particle Zak phase and the winding number
        (the two expensive per-point calls, plus they are physically wrong
        once Delta != 0).  Use this for fast smoke tests — the feature fields
        are still all computed.  The skipped fields are written as NaN / 0.
    save_path : str or None
        Output .npz path.  Required when the dataset is large enough to
        trigger streaming.
    verbose : bool
        Print grid info, progress and diagnostics.
    stream_threshold_gib : float
        If the estimated in-memory size exceeds this, write the dataset to
        disk incrementally (one point at a time) instead of accumulating
        all points in RAM first.

    Returns
    -------
    data : dict
        The saved arrays.  With streaming this holds only the axis arrays,
        because the grids were written straight to disk.
    """
    # ── resolve the swept axes ───────────────────────────────────────
    rng_V = _norm_range(V_range, 0.0, 0.0)
    rng_D = _norm_range(Delta_range, 0.0, 0.0)
    rng_m = _norm_range(mu_range, 0.0, 0.0)
    rng_DU = _norm_range(DeltaU_range, 0.0, 0.0)

    t1_vals = (_refined_linspace(*t1_range, n_t1) if refine_boundary
               else np.linspace(*t1_range, n_t1))
    t2_vals = (_refined_linspace(*t2_range, n_t2) if refine_boundary
               else np.linspace(*t2_range, n_t2))
    U_vals = np.linspace(*U_range, n_U)
    V_vals = _axis_values(rng_V, n_V, refine_boundary) if rng_V else None
    D_vals = _axis_values(rng_D, n_Delta, refine_boundary) if rng_D else None
    mu_vals = _axis_values(rng_m, n_mu, refine_boundary) if rng_m else None
    DU_vals = _axis_values(rng_DU, n_DeltaU, refine_boundary) if rng_DU else None

    axes = [("t1", t1_vals), ("t2", t2_vals), ("U", U_vals)]
    if V_vals is not None:
        axes.append(("V", V_vals))
    if D_vals is not None:
        axes.append(("Delta", D_vals))
    if mu_vals is not None:
        axes.append(("mu", mu_vals))
    if DU_vals is not None:
        axes.append(("DeltaU", DU_vals))
    shape = tuple(len(v) for _, v in axes)
    n_total = int(np.prod(shape))

    if verbose:
        print(f"Grid: {' x '.join(f'{k}={n}' for k, n in zip([a for a, _ in axes], shape))}"
              f" = {n_total} points")
        for name, vals in axes:
            print(f"  {name:5s} in [{vals[0]:g}, {vals[-1]:g}],  n = {len(vals)}")
        print(f"  L = {L}  (half-filling, OBC)")

    # ── physics diagnostics on the declared grid ─────────────────────
    warns = _staggered_axis_note(D_vals, t1_vals, t2_vals)
    if V_vals is None:
        warns.append("V not swept (V=0)")
    if (D_vals is not None) and (D_vals.max() > 0 or D_vals.min() < 0):
        warns.append(
            "Delta is swept: the non-interacting SSH winding number "
            "(sign(t2-t1)) is NOT the physical invariant once Delta != 0 "
            "(chiral symmetry is broken). The 'winding_number' field is kept "
            "as a reference only.")
    if mu_vals is not None:
        warns.append(
            "mu is swept but the ensemble is canonical at fixed half-filling: "
            "every observable is exactly mu-independent.")
    if DU_vals is not None:
        warns.append(
            "DeltaU is swept (staggered Hubbard term): the canonical half-filling "
            "sector is still N = L, but the term breaks particle-hole symmetry "
            "AND modulates correlations by sublattice, so the ground state does "
            "change with DeltaU.")
    if verbose:
        for w in warns:
            print(f"  [{w}]")

    # ── pre-build shared basis and correlation operators ─────────────
    basis = spinful_fermion_basis_1d(L, Nf=(L // 2, L // 2))
    basis_proto = SSHModel(L, 1.0, 1.0, 0.0)
    basis_proto._basis = basis
    basis_proto._build_corr_ops()
    ref_ops = basis_proto._corr_ops

    # ── estimated memory ─────────────────────────────────────────────
    per_point = (8 * (1 + n_eig_save + L * L + n_eig_save + L + 4)
                 + n_eig_save + L * L)
    est_gib = n_total * per_point / 1024 ** 3
    streaming = est_gib > float(stream_threshold_gib)
    if streaming and save_path is None:
        raise ValueError(
            f"Dataset needs ~{est_gib:.2f} GiB in RAM, above "
            f"stream_threshold_gib={stream_threshold_gib}. Provide save_path "
            f"to enable incremental (streaming) writing, or raise the threshold.")

    def _compute(model, gs):
        corr, _ = model.get_correlation_matrix(gs)
        _, ent_spec = model.get_entanglement_spectrum(gs, n_max=n_eig_save)
        if compute_labels:
            # NOTE: compute_sp_zak_phase uses the HOPPING-ONLY L x L matrix,
            # so it is blind to Delta (and to mu).  With Delta != 0 the field
            # below does NOT give the physical boundary.  The many-body
            # Z2 charge Berry phase (plan B) is the label to use instead.
            zak, zak_info = model.compute_sp_zak_phase(n_theta=n_theta, verbose=False)
            W, _ = model.compute_winding_number()
        else:
            zak, zak_info, W = np.nan, {"overlap_min": np.nan, "min_gap": np.nan}, 0
        return dict(
            spectra=model.get_spectrum(n_eig_save),
            corr_matrices=corr,
            ent_spectra=ent_spec,
            double_occupancy=model.get_double_occupancy(gs),
            staggered_charge=model.get_staggered_charge_density(corr_matrix=corr),
            staggered_mag_sq=model.get_staggered_magnetization_squared(gs),
            bond_alternation=model.get_bond_order_alternation(corr_matrix=corr),
            total_occupancy=float(np.trace(corr).real),
            zak_phase=zak,
            zak_overlap_min=zak_info["overlap_min"],
            zak_min_gap=zak_info["min_gap"],
            winding_number=W,
        )

    npz_kwargs = dict(L=L, n_eig_save=n_eig_save, t1_arr=t1_vals,
                      t2_arr=t2_vals, U_arr=U_vals)
    if V_vals is not None:
        npz_kwargs["V_arr"] = V_vals
    if D_vals is not None:
        npz_kwargs["Delta_arr"] = D_vals
    if mu_vals is not None:
        npz_kwargs["mu_arr"] = mu_vals
    if DU_vals is not None:
        npz_kwargs["DeltaU_arr"] = DU_vals
    npz_kwargs["grid_shape"] = np.asarray(shape, dtype=np.int64)

    t0 = time.perf_counter()

    if not streaming:
        # ── in-memory path (fast; small/none sweeps of Delta, mu) ────
        spectra = np.empty((n_total, n_eig_save))
        ener = np.empty(n_total)
        corr_mat = np.empty((n_total, L, L))
        ent_spec = np.empty((n_total, n_eig_save))
        docc = np.empty((n_total, L))
        stag_chg = np.empty(n_total)
        stag_mag = np.empty(n_total)
        bond_alt = np.empty(n_total)
        zak_a = np.empty(n_total)
        zak_ov = np.empty(n_total)
        zak_gp = np.empty(n_total)
        wind = np.empty(n_total, dtype=np.int8)
        occ_tot = np.empty(n_total)

        idx = 0
        for combo in product(*[v for _, v in axes]):
            p = dict(zip([a for a, _ in axes], combo))
            model = SSHModel(L, p["t1"], p["t2"], p["U"], V=p.get("V", 0.0),
                             Delta=p.get("Delta", 0.0), mu=p.get("mu", 0.0),
                             DeltaU=p.get("DeltaU", 0.0))
            model._basis = basis
            model._corr_ops = ref_ops
            model.build_hamiltonian()
            energy, gs = model.get_ground_state()
            v = _compute(model, gs)
            ener[idx] = energy
            spectra[idx] = v["spectra"]
            corr_mat[idx] = v["corr_matrices"]
            ent_spec[idx] = v["ent_spectra"]
            docc[idx] = v["double_occupancy"]
            stag_chg[idx] = v["staggered_charge"]
            stag_mag[idx] = v["staggered_mag_sq"]
            bond_alt[idx] = v["bond_alternation"]
            zak_a[idx] = v["zak_phase"]
            zak_ov[idx] = v["zak_overlap_min"]
            zak_gp[idx] = v["zak_min_gap"]
            wind[idx] = v["winding_number"]
            occ_tot[idx] = v["total_occupancy"]
            idx += 1
            if verbose and (idx % 50 == 0 or idx == n_total):
                el = time.perf_counter() - t0
                print(f"  [{idx:5d}/{n_total}] {idx/n_total*100:5.1f}%  "
                      f"elapsed {el:.1f}s  ETA {el/idx*(n_total-idx):.1f}s")

        data = dict(
            energies=ener.reshape(shape),
            spectra=spectra.reshape((*shape, n_eig_save)),
            corr_matrices=corr_mat.reshape((*shape, L, L)),
            ent_spectra=ent_spec.reshape((*shape, n_eig_save)),
            double_occupancy=docc.reshape((*shape, L)),
            staggered_charge=stag_chg.reshape(shape),
            staggered_mag_sq=stag_mag.reshape(shape),
            bond_alternation=bond_alt.reshape(shape),
            total_occupancy=occ_tot.reshape(shape),
            zak_phase=zak_a.reshape(shape),
            zak_overlap_min=zak_ov.reshape(shape),
            zak_min_gap=zak_gp.reshape(shape),
            winding_number=wind.reshape(shape),
        )
        data.update(npz_kwargs)
        if save_path is not None:
            np.savez(save_path, **data)
            if verbose:
                print(f"\n✓ Dataset saved -> {save_path}  ({est_gib:.2f} GiB)")
    else:
        # ── streaming path (large grids: constant RAM) ───────────────
        if verbose:
            print(f"  Estimated in-RAM size {est_gib:.2f} GiB > "
                  f"{stream_threshold_gib} GiB -> streaming to disk")
        grid_spec = [
            ("energies", (), np.float64),
            ("spectra", (n_eig_save,), np.float64),
            ("corr_matrices", (L, L), np.float64),
            ("ent_spectra", (n_eig_save,), np.float64),
            ("double_occupancy", (L,), np.float64),
            ("staggered_charge", (), np.float64),
            ("staggered_mag_sq", (), np.float64),
            ("bond_alternation", (), np.float64),
            ("total_occupancy", (), np.float64),
            ("zak_phase", (), np.float64),
            ("zak_overlap_min", (), np.float64),
            ("zak_min_gap", (), np.float64),
            ("winding_number", (), np.int8),
        ]
        writers = {name: open(f"{save_path}.{name}.npy", "wb+")
                   for name, _, _ in grid_spec}
        dtypes = {name: dt for name, _, dt in grid_spec}
        file_handles = list(writers.values())
        try:
            for name, tail, dt in grid_spec:
                np.lib.format.write_array_header_1_0(
                    writers[name], {"descr": np.lib.format.dtype_to_descr(dt),
                                    "fortran_order": False, "shape": (*shape, *tail)})
            idx = 0
            for combo in product(*[v for _, v in axes]):
                p = dict(zip([a for a, _ in axes], combo))
                model = SSHModel(L, p["t1"], p["t2"], p["U"], V=p.get("V", 0.0),
                                 Delta=p.get("Delta", 0.0), mu=p.get("mu", 0.0),
                                 DeltaU=p.get("DeltaU", 0.0))
                model._basis = basis
                model._corr_ops = ref_ops
                model.build_hamiltonian()
                energy, gs = model.get_ground_state()
                v = _compute(model, gs)
                vals = {"energies": energy, **v}
                for name, _, _ in grid_spec:
                    writers[name].write(
                        np.ascontiguousarray(np.asarray(vals[name],
                                                        dtype=dtypes[name])).tobytes())
                idx += 1
                if verbose and (idx % 50 == 0 or idx == n_total):
                    el = time.perf_counter() - t0
                    print(f"  [{idx:5d}/{n_total}] {idx/n_total*100:5.1f}%  "
                          f"elapsed {el:.1f}s  ETA {el/idx*(n_total-idx):.1f}s")
        finally:
            for fh in file_handles:
                fh.close()

        # assemble the .npz from the .npy members and clean up
        arrays = {name: np.load(f"{save_path}.{name}.npy", mmap_mode="r")
                  for name, _, _ in grid_spec}
        np.savez(save_path, **{**npz_kwargs, **arrays})
        for name, _, _ in grid_spec:
            try:
                os.remove(f"{save_path}.{name}.npy")
            except OSError:
                pass
        if verbose:
            print(f"\n✓ Dataset saved (streamed) -> {save_path}")

        data = dict(npz_kwargs)

    if verbose:
        el = time.perf_counter() - t0
        print(f"  Total time: {el:.1f}s  ({el/max(n_total,1):.4f}s/point)")
        if not streaming:
            mg = data["zak_min_gap"]
            ngap = int((mg < 1e-3).sum())
            print(f"  Gap-closing points (zak_min_gap < 1e-3): {ngap}/{n_total}")

    return data


# ══════════════════════════════════════════════════════════════════════
#  Demo / CLI
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SSH-Hubbard exact diagonalisation")
    parser.add_argument("--L", type=int, default=6, help="System size (even)")
    parser.add_argument("--t1", type=float, default=1.0, help="Odd-bond hopping")
    parser.add_argument("--t2", type=float, default=0.8, help="Even-bond hopping")
    parser.add_argument("--U", type=float, default=2.0, help="Hubbard interaction")
    parser.add_argument("--V", type=float, default=0.0, help="Nearest-neighbour Coulomb repulsion")
    parser.add_argument("--Delta", type=float, default=0.0,
                        help="On-site staggered potential (breaks chiral symmetry)")
    parser.add_argument("--mu", type=float, default=0.0,
                        help="On-site uniform chemical potential (spectator at fixed half-filling)")
    parser.add_argument("--DeltaU", type=float, default=0.0,
                        help="On-site staggered Hubbard interaction (modulates U by sublattice)")
    parser.add_argument("--spectrum", action="store_true", help="Print low-lying spectrum")
    parser.add_argument("--corr", action="store_true", help="Print correlation matrix")
    parser.add_argument("--dataset", action="store_true", help="Generate full dataset")
    parser.add_argument("--save", type=str, default=None, help="Save path for .npz")
    parser.add_argument("--n-t1", type=int, default=16)
    parser.add_argument("--n-t2", type=int, default=16)
    parser.add_argument("--n-U", type=int, default=9)
    parser.add_argument("--n-V", type=int, default=11,
                        help="Number of V grid points (only for --dataset)")
    parser.add_argument("--n-Delta", type=int, default=9,
                        help="Number of Delta grid points")
    parser.add_argument("--n-mu", type=int, default=5,
                        help="Number of mu grid points")
    parser.add_argument("--n-DeltaU", type=int, default=9,
                        help="Number of DeltaU (staggered Hubbard) grid points")
    parser.add_argument("--V-start", type=float, default=0.0,
                        help="V sweep start (default 0; set --V-end > 0 to enable sweep)")
    parser.add_argument("--V-end", type=float, default=0.0,
                        help="V sweep end (default 0 = no sweep)")
    parser.add_argument("--Delta-start", type=float, default=0.0,
                        help="Delta sweep start (default 0 = no sweep)")
    parser.add_argument("--Delta-end", type=float, default=0.0,
                        help="Delta sweep end")
    parser.add_argument("--mu-start", type=float, default=0.0,
                        help="mu sweep start (default 0 = no sweep)")
    parser.add_argument("--mu-end", type=float, default=0.0,
                        help="mu sweep end")
    parser.add_argument("--DeltaU-start", type=float, default=0.0,
                        help="DeltaU sweep start (default 0 = no sweep)")
    parser.add_argument("--DeltaU-end", type=float, default=0.0,
                        help="DeltaU sweep end")
    parser.add_argument("--labels", choices=["on", "off"], default="on",
                        help="Compute the single-particle Zak phase / winding number "
                             "(off = faster; also they are invalid once Delta != 0)")
    parser.add_argument("--uniform-t", action="store_true",
                        help="Use a uniform t1/t2 grid instead of the arcsine-refined one")
    parser.add_argument("--stream-threshold-gib", type=float, default=1.5,
                        help="Above this estimated RAM use, write the dataset incrementally")
    parser.add_argument("--t1-start", type=float, default=0.25,
                        help="t1 sweep start (dataset mode)")
    parser.add_argument("--t1-end", type=float, default=4.0,
                        help="t1 sweep end (dataset mode)")
    parser.add_argument("--t2-start", type=float, default=0.25,
                        help="t2 sweep start (dataset mode)")
    parser.add_argument("--t2-end", type=float, default=4.0,
                        help="t2 sweep end (dataset mode)")
    parser.add_argument("--U-start", type=float, default=0.0,
                        help="U sweep start (dataset mode)")
    parser.add_argument("--U-end", type=float, default=4.0,
                        help="U sweep end (dataset mode)")
    args = parser.parse_args()

    if args.dataset:
        # ── generate full dataset ────────────────────────────────────
        save = args.save or os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            f"ssh_dataset_L{args.L}.npz",
        )
        V_range = (
            (args.V_start, args.V_end)
            if abs(args.V_end - args.V_start) > 1e-12
            else None
        )
        Delta_range = (
            (args.Delta_start, args.Delta_end)
            if abs(args.Delta_end - args.Delta_start) > 1e-12
            else None
        )
        mu_range = (
            (args.mu_start, args.mu_end)
            if abs(args.mu_end - args.mu_start) > 1e-12
            else None
        )
        DeltaU_range = (
            (args.DeltaU_start, args.DeltaU_end)
            if abs(args.DeltaU_end - args.DeltaU_start) > 1e-12
            else None
        )
        generate_dataset(
            L=args.L,
            t1_range=(args.t1_start, args.t1_end),
            t2_range=(args.t2_start, args.t2_end),
            U_range=(args.U_start, args.U_end),
            V_range=V_range,
            Delta_range=Delta_range,
            mu_range=mu_range,
            DeltaU_range=DeltaU_range,
            n_t1=args.n_t1,
            n_t2=args.n_t2,
            n_U=args.n_U,
            n_V=args.n_V,
            n_Delta=args.n_Delta,
            n_mu=args.n_mu,
            n_DeltaU=args.n_DeltaU,
            refine_boundary=not args.uniform_t,
            compute_labels=(args.labels == "on"),
            save_path=save,
            verbose=True,
            stream_threshold_gib=args.stream_threshold_gib,
        )
    else:
        # ── single-point demo ────────────────────────────────────────
        model = SSHModel(args.L, args.t1, args.t2, args.U, V=args.V,
                         Delta=args.Delta, mu=args.mu, DeltaU=args.DeltaU)
        print(f"SSH model:  L={args.L}  t1={args.t1}  t2={args.t2}"
              f"  U={args.U}  V={args.V}  Delta={args.Delta}  mu={args.mu}"
              f"  DeltaU={args.DeltaU}")
        print(f"  Basis size = {model._build_basis().Ns}")
        E0, gs = model.get_ground_state()
        print(f"  Ground-state energy E₀ = {E0:.10f}")

        if args.spectrum:
            spec = model.get_spectrum(10)
            print(f"  Low-lying spectrum (first 10):")
            for n, e in enumerate(spec):
                print(f"    E_{n} = {e:.8f}")

        if args.corr:
            corr, _ = model.get_correlation_matrix(gs)
            print(f"  Correlation matrix ⟨c†_i c_j⟩:")
            np.set_printoptions(precision=6, suppress=True, linewidth=100)
            print(corr)
            # Also print the diagonal occupations
            occ = np.diag(corr).real
            print(f"  Site occupations n_i = diag(ρ): {occ}")
            print(f"  Total occupancy Σ n_i = {occ.sum():.4f}  "
                  f"(expected {args.L})")
