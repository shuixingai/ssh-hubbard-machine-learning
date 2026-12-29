"""Small toric-code logical-sector dataset and local-information audits.

The states here are exact finite-size stabilizer states on a periodic
``lx * ly`` toric lattice (``2 * lx * ly`` qubits).  The two logical sectors
differ by a non-contractible logical operator.  They are a controlled mechanism
pilot for local-information matching, not an equilibrium phase-transition
dataset or a substitute for a QCNN experiment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class ToricSectorData:
    n_qubits: int
    lx: int
    ly: int
    states: np.ndarray
    labels: np.ndarray
    group_ids: np.ndarray
    stabilizer_residual: float
    logical_z_residual: float
    base_orthogonality: float


def edge_h(lx: int, ly: int, x: int, y: int) -> int:
    """Horizontal edge between vertices (x,y) and (x+1,y)."""
    return 2 * ((x % lx) + (y % ly) * lx)


def edge_v(lx: int, ly: int, x: int, y: int) -> int:
    """Vertical edge between vertices (x,y) and (x,y+1)."""
    return 2 * ((x % lx) + (y % ly) * lx) + 1


def toric_stabilizers(lx: int, ly: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Return (vertex X stars, face Z plaquettes) on the edge lattice.

    The horizontal/vertical edge indices are the standard square-lattice toric
    code incidence.  A vertex's star and an adjacent face's path share either
    zero or two edges, so the two sets commute exactly.
    """
    stars: List[Tuple[int, int]] = []
    plaqs: List[Tuple[int, int]] = []
    for y in range(ly):
        for x in range(lx):
            xmask = 0
            for e in (edge_h(lx, ly, x, y), edge_h(lx, ly, (x - 1) % lx, y),
                      edge_v(lx, ly, x, y), edge_v(lx, ly, x, (y - 1) % ly)):
                xmask |= 1 << e
            stars.append((xmask, 0))
            zmask = 0
            for e in (edge_h(lx, ly, x, y), edge_h(lx, ly, x, (y + 1) % ly),
                      edge_v(lx, ly, x, y), edge_v(lx, ly, (x + 1) % lx, y)):
                zmask |= 1 << e
            plaqs.append((0, zmask))
    return stars, plaqs


def logical_z_masks(lx: int, ly: int) -> Tuple[int, int]:
    """One horizontal and one vertical logical Z loop on the edge torus."""
    zh = 0
    for x in range(lx):
        zh |= 1 << edge_h(lx, ly, x, 0)
    zv = 0
    for y in range(ly):
        zv |= 1 << edge_v(lx, ly, 0, y)
    return zh, zv


def _apply_pauli(psi: np.ndarray, n_qubits: int, xmask: int, zmask: int, phase: float = 1.0) -> np.ndarray:
    """Apply phase * X^xmask Z^zmask to a state vector in the computational basis."""
    dim = 1 << n_qubits
    idx = np.arange(dim, dtype=np.int64)
    sign = np.ones(dim, dtype=np.complex128)
    bits = zmask
    while bits:
        low = bits & -bits
        bit = low.bit_length() - 1
        sign *= 1.0 - 2.0 * ((idx >> bit) & 1)
        bits ^= low
    return phase * sign * psi[idx ^ xmask]


def _project(psi: np.ndarray, n_qubits: int, xmask: int, zmask: int, sign: float) -> np.ndarray:
    out = psi + sign * _apply_pauli(psi, n_qubits, xmask, zmask, 1.0)
    return 0.5 * out


def _project_z_eigenspace(psi: np.ndarray, n_qubits: int, zmask: int, sign: float) -> np.ndarray:
    """Project with P=(I+sign Z_zmask)/2 (same helper for consistency)."""
    return _project(psi, n_qubits, 0, zmask, sign)


def _build_logical_state(lx: int, ly: int, zh_sign: float, zv_sign: float) -> np.ndarray:
    """Build an exact toric-code logical state with chosen logical Z signs.

    The toric-code ground space is found by an explicit computational-basis
    seed obeying all plaquette-Z parities and both logical-loop parities; the
    X-star orbit then gives the equal-weight stabilizer superposition.  This
    avoids relying on a non-commuting projection order for small torus sizes.
    """
    n = 2 * lx * ly
    zh, zv = logical_z_masks(lx, ly)
    stars, plaqs = toric_stabilizers(lx, ly)
    dim = 1 << n

    def parity(mask: int, bits: int) -> int:
        return (mask & bits).bit_count() & 1

    seed_mask = None
    for bits in range(dim):
        if any(parity(zmask, bits) for _, zmask in plaqs):
            continue
        if parity(zh, bits) != (0 if zh_sign > 0 else 1):
            continue
        if parity(zv, bits) != (0 if zv_sign > 0 else 1):
            continue
        seed_mask = bits
        break
    if seed_mask is None:
        raise RuntimeError("no toric-code basis state satisfies the stabilizer parities")

    orbit: set[int] = {seed_mask}
    for xmask, _ in stars:
        orbit |= {state ^ xmask for state in list(orbit)}
    psi = np.zeros(dim, dtype=np.complex128)
    psi[list(orbit)] = 1.0
    psi /= np.linalg.norm(psi)
    return psi


def stabilizer_residual(state: np.ndarray, lx: int, ly: int) -> float:
    """Maximum ||(I-P)|psi>|| over all toric stabilizers (should be ~0)."""
    n = 2 * lx * ly
    psi = np.asarray(state, dtype=np.complex128)
    stars, plaqs = toric_stabilizers(lx, ly)
    worst = 0.0
    for xmask, zmask in stars + plaqs:
        res = psi - _apply_pauli(psi, n, xmask, zmask)
        worst = max(worst, float(np.linalg.norm(res)))
    return worst


def logical_z_residual(state: np.ndarray, lx: int, ly: int, zh_sign: float, zv_sign: float) -> float:
    n = 2 * lx * ly
    psi = np.asarray(state, dtype=np.complex128)
    zh, zv = logical_z_masks(lx, ly)
    e1 = np.linalg.norm(psi - zh_sign * _apply_pauli(psi, n, 0, zh))
    e2 = np.linalg.norm(psi - zv_sign * _apply_pauli(psi, n, 0, zv))
    return float(max(e1, e2))


def _apply_local_pauli_string(state: np.ndarray, n_qubits: int, choices: Sequence[int]) -> np.ndarray:
    """Apply a common product of single-qubit Paulis; 0=I, 1=X, 2=Y, 3=Z."""
    psi = np.asarray(state, dtype=np.complex128).copy()
    for site, choice in enumerate(choices):
        if choice == 0:
            continue
        bit = 1 << site
        if choice == 1:  # X
            psi = psi[np.arange(psi.size) ^ bit]
        elif choice == 3:  # Z
            idx = np.arange(psi.size)
            psi = psi * np.where((idx >> site) & 1, -1.0, 1.0)
        elif choice == 2:  # Y = i X Z
            idx = np.arange(psi.size)
            psi = 1j * np.where((idx >> site) & 1, -1.0, 1.0) * psi[idx ^ bit]
        else:
            raise ValueError("Pauli choice must be 0..3")
    return psi / max(float(np.linalg.norm(psi)), 1e-300)


def build_dataset(
    lx: int = 3,
    ly: int = 3,
    n_samples_per_class: int = 4,
    seed: int = 0,
    noise: float = 0.0,
) -> ToricSectorData:
    """Generate paired independent logical-sector representatives.

    Each pair applies the *same* random local Pauli string to both sectors.  As
    a result every local reduced density matrix is identical across the label
    (for ideal stabilizer states and even for these common local perturbations),
    while the two global states remain orthogonal.  ``noise`` is the per-site
    probability that a common Pauli error is inserted.
    """
    if lx < 2 or ly < 2 or n_samples_per_class < 1:
        raise ValueError("lx, ly >= 2 and n_samples_per_class >= 1 are required")
    if not 0.0 <= noise <= 1.0:
        raise ValueError("noise must lie in [0, 1]")
    n = 2 * lx * ly
    base0 = _build_logical_state(lx, ly, 1.0, 1.0)
    base1 = _build_logical_state(lx, ly, -1.0, 1.0)
    rng = np.random.default_rng(seed)
    states: List[np.ndarray] = []
    groups: List[int] = []
    for pair in range(n_samples_per_class):
        choices = np.where(rng.random(n) < noise, rng.integers(1, 4, size=n), 0)
        s0 = _apply_local_pauli_string(base0, n, choices)
        s1 = _apply_local_pauli_string(base1, n, choices)
        states.extend([s0, s1])
        groups.extend([pair, pair])
    labels = np.tile(np.array([0, 1], dtype=np.int8), n_samples_per_class)
    return ToricSectorData(
        n_qubits=n,
        lx=lx,
        ly=ly,
        states=np.asarray(states),
        labels=labels,
        group_ids=np.asarray(groups, dtype=np.int32),
        stabilizer_residual=stabilizer_residual(base0, lx, ly),
        logical_z_residual=max(logical_z_residual(base0, lx, ly, 1.0, 1.0),
                               logical_z_residual(base1, lx, ly, -1.0, 1.0)),
        base_orthogonality=float(abs(np.vdot(base0, base1))),
    )


def local_rdm(state: np.ndarray, n_qubits: int, sites: Sequence[int]) -> np.ndarray:
    """Reduced density matrix of an arbitrary subset of qubit sites."""
    psi = np.asarray(state, dtype=np.complex128)
    if psi.ndim != 1 or psi.size != (1 << n_qubits):
        raise ValueError("state must be a size-2^n vector")
    sites = [int(s) for s in sites]
    if len(set(sites)) != len(sites) or any(s < 0 or s >= n_qubits for s in sites):
        raise ValueError("sites must be distinct qubit indices")
    if not sites:
        return np.ones((1, 1), dtype=np.complex128)
    tensor = psi.reshape([2] * n_qubits)
    # In C-order reshape axis 0 is the most-significant bit (n-1).
    sub_axes = [n_qubits - 1 - s for s in sites]
    env_axes = [a for a in range(n_qubits) if a not in sub_axes]
    t = np.transpose(tensor, sub_axes + env_axes).reshape(1 << len(sites), -1)
    rho = t @ t.conj().T
    trace = float(np.trace(rho).real)
    if trace <= 0:
        raise RuntimeError("local RDM has non-positive trace")
    return rho / trace


def local_rdm1(state: np.ndarray, n_qubits: int) -> np.ndarray:
    """Return one-site RDMs for every qubit, shape (n,2,2)."""
    return np.asarray([local_rdm(state, n_qubits, [i]) for i in range(n_qubits)])


def local_rdm2(state: np.ndarray, n_qubits: int) -> Dict[Tuple[int, int], np.ndarray]:
    """Return two-site RDMs for every unordered pair; keys are sorted (i,j)."""
    return {
        (i, j): local_rdm(state, n_qubits, [i, j])
        for i in range(n_qubits)
        for j in range(i + 1, n_qubits)
    }


def local_rdm_subset(state: np.ndarray, n_qubits: int, sites: Sequence[int]) -> np.ndarray:
    """Named wrapper: reduced density matrix of an arbitrary contiguous region."""
    return local_rdm(state, n_qubits, sites)


def rdm_match_score(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def rdm_match_by_site_pair(rdm_a: Dict[Tuple[int, int], np.ndarray],
                           rdm_b: Dict[Tuple[int, int], np.ndarray]) -> np.ndarray:
    """Per-pair Frobenius distances; returns array ordered by lexicographic keys."""
    keys = sorted(rdm_a)
    if keys != sorted(rdm_b):
        raise ValueError("two-site RDM key sets differ")
    return np.array([rdm_match_score(rdm_a[k], rdm_b[k]) for k in keys], dtype=float)


def region_sites(lx: int, ly: int, width: int, height: int, x0: int = 0, y0: int = 0) -> Tuple[int, ...]:
    """Contiguous rectangular vertex-block edge sites on the torus (unique indices)."""
    if not (1 <= width <= lx and 1 <= height <= ly):
        raise ValueError("region must fit on the torus")
    sites: List[int] = []
    seen: set[int] = set()
    for dy in range(height):
        for dx in range(width):
            x = (x0 + dx) % lx
            y = (y0 + dy) % ly
            for e in (edge_h(lx, ly, x, y), edge_v(lx, ly, x, y)):
                if e not in seen:
                    seen.add(e)
                    sites.append(e)
    return tuple(sorted(sites))


def sample_computational_shots(
    states: np.ndarray, n_qubits: int, n_shots: int, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Finite-shot computational-basis samples from exact state probabilities.

    Returns (bitstrings, counts).  bitstrings shape (n_samples, n_shots) int64
    with qubit i in bit i (LSB = site 0); counts shape (n_samples, 2**n_qubits).
    Each sample is measured independently; paired logical sectors use the same
    number of shots but independent RNG streams, as real shots would be.
    """
    data = np.asarray(states, dtype=np.complex128)
    if data.ndim == 1:
        data = data[None, :]
    if data.ndim != 2 or data.shape[1] != (1 << n_qubits):
        raise ValueError("states must have shape (n_samples, 2^n)")
    if n_shots < 1:
        raise ValueError("n_shots >= 1 is required")
    rng = np.random.default_rng(seed)
    probs = np.abs(data) ** 2
    probs /= probs.sum(axis=1, keepdims=True)
    bitstrings = np.empty((data.shape[0], n_shots), dtype=np.int64)
    counts = np.zeros((data.shape[0], 1 << n_qubits), dtype=np.int64)
    for row in range(data.shape[0]):
        draws = rng.choice(1 << n_qubits, size=n_shots, p=probs[row])
        bitstrings[row] = draws
        counts[row] = np.bincount(draws, minlength=1 << n_qubits)
    return bitstrings, counts


def rdm_from_counts(
    bitstrings: np.ndarray, n_qubits: int, sites: Sequence[int]
) -> np.ndarray:
    """Empirical local RDM from finite-shot bitstrings on a site subset.

    Empirical computational-basis marginal; returns a diagonal RDM estimate.
    The diagonal entries are marginal probabilities over the requested sites,
    ordered with the first requested site as the most-significant bit. This is
    a finite-shot statistical estimate, not full tomography (coherences are
    not estimated and this function alone does not detect local phase differences).
    """
    sites = [int(s) for s in sites]
    if not sites:
        raise ValueError("at least one site is required")
    if len(set(sites)) != len(sites) or any(s < 0 or s >= n_qubits for s in sites):
        raise ValueError("sites must be distinct qubit indices")
    shots = np.asarray(bitstrings, dtype=np.int64).ravel()
    if shots.size == 0:
        raise ValueError("finite shots are required")
    m = len(sites)
    idx = np.zeros(shots.size, dtype=np.int64)
    for pos, site in enumerate(sites):
        idx |= ((shots >> site) & 1) << (m - 1 - pos)
    counts = np.bincount(idx, minlength=1 << m).astype(np.float64)
    return np.diag(counts / shots.size)


def single_qubit_pauli_after_rotation(
    psi: np.ndarray, n_qubits: int, q: int, axis: int
) -> float:
    """Exact single-qubit Pauli expectation <psi| sigma_axis(q) |psi>."""
    dim = 1 << n_qubits
    idx = np.arange(dim, dtype=np.int64)
    bit = (idx >> q) & 1
    flip = idx ^ (1 << q)
    if axis == 0:  # X
        return float(np.real(np.vdot(psi, psi[flip])))
    if axis == 1:  # Y: sigma_y = i X Z, so <Y> = Im(<psi|XZ|psi>) with Z=(1-2bit).
        # chk(bit=1): XZ|1>= i|0>*conj? -> use i*(Z psi)[flip]; Z eigenvalue on bit.
        zpsi = (1.0 - 2.0 * bit) * psi
        return float(np.real(np.vdot(psi, 1j * zpsi[flip])))
    if axis == 2:  # Z
        return float(np.real(np.sum(np.abs(psi) ** 2 * (1 - 2 * bit))))
    raise ValueError("axis must be 0=X, 1=Y, 2=Z")


def _measure_probabilities(psi: np.ndarray, n_qubits: int, axis: int) -> np.ndarray:
    """Computational-basis probabilities after rotating the measurement axis to Z.

    axis: 0=X, 1=Y, 2=Z.  Per qubit we map axis eigenstates to |0>,|1>:
      X: |+> -> |0>, |-> -> |1>   (out0=(b+a)/sqrt2, out1=(b-a)/sqrt2)
      Y: |+i> -> |0>, |-i> -> |1> (out0=(b-i*a)/sqrt2, out1=(b+i*a)/sqrt2)
    with (b=amp(bit0), a=amp(bit1)).  The computational outcome's (1-2bit) then
    equals the axis eigenvalue and agrees with ``single_qubit_pauli_after_rotation``.
    """
    dim = 1 << n_qubits
    idx = np.arange(dim, dtype=np.int64)
    v = np.asarray(psi, dtype=np.complex128).copy()
    if axis == 2:
        return np.abs(v) ** 2
    for q in range(n_qubits):
        bit = (idx >> q) & 1
        hi = idx[bit == 1]
        lo = idx[bit == 0]
        a, b = v[hi].copy(), v[lo].copy()
        if axis == 0:
            v[hi] = (b - a) / np.sqrt(2.0)
            v[lo] = (b + a) / np.sqrt(2.0)
        elif axis == 1:
            v[hi] = (b + 1j * a) / np.sqrt(2.0)
            v[lo] = (b - 1j * a) / np.sqrt(2.0)
    return np.abs(v) ** 2


def sample_pauli_shots(
    states: np.ndarray, n_qubits: int, n_shots: int, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Finite-shot single-qubit Pauli data from rotated-state measurements.

    For each sample and each axis X, Y, Z we rotate the whole state into the
    computational basis, draw ``n_shots`` shots from the exact rotated
    probabilities, and estimate single-qubit expectations from those shots.
    Both the expectation features and the full-basis shot histograms come from
    the SAME shots, so CNN/QCNN features and the histogram kernel see one
    consistent finite-shot dataset.

    Returns (features, counts):
      features: (n_samples, 3*n_qubits), order [X_0,Y_0,Z_0, X_1,...]
      counts:   (n_samples, 3, 1<<n_qubits), order [X, Y, Z]
    """
    data = np.asarray(states, dtype=np.complex128)
    if data.ndim == 1:
        data = data[None, :]
    if data.ndim != 2 or data.shape[1] != (1 << n_qubits):
        raise ValueError("states must have shape (n_samples, 2^n)")
    if n_shots < 1:
        raise ValueError("n_shots >= 1 is required")
    rng = np.random.default_rng(seed)
    dim = 1 << n_qubits
    feats = np.empty((data.shape[0], 3 * n_qubits), dtype=np.float64)
    counts = np.zeros((data.shape[0], 3, dim), dtype=np.int64)
    for row, psi in enumerate(data):
        for axis in (0, 1, 2):
            probs = _measure_probabilities(psi, n_qubits, axis)
            draws = rng.choice(dim, size=n_shots, p=probs)
            counts[row, axis] = np.bincount(draws, minlength=dim)
            bits = ((draws[:, None] >> np.arange(n_qubits)[None, :]) & 1)
            emp = 1.0 - 2.0 * bits.mean(axis=0)
            for q in range(n_qubits):
                feats[row, 3 * q + axis] = emp[q]
    return feats, counts


def histogram_kernel_matrix(
    counts: np.ndarray, n_shots: int, axes: Sequence[int] = (0, 1, 2)
) -> np.ndarray:
    """Normalized Bhattacharyya overlap kernel over finite-shot histograms.

    K(i,j) = mean over selected axes of sum_x sqrt(p_i(x) p_j(x)).
    """
    c = np.asarray(counts, dtype=np.float64)
    p = c / max(1.0, float(n_shots))
    out = np.zeros((c.shape[0], c.shape[0]), dtype=np.float64)
    for axis in axes:
        q = np.sqrt(p[:, axis, :])
        out += q @ q.T
    return out / len(axes)


def logical_z_shots(
    states: np.ndarray, n_qubits: int, lx: int, ly: int, n_shots: int, seed: int
) -> np.ndarray:
    """Finite-shot single estimates of the horizontal logical-Z loop parity.

    Measures every edge qubit in the Z basis (one computational-basis shot per
    draw), then reports the product of (1 - 2*bit) over the edges of the
    horizontal logical-Z loop, i.e. one sample of the logical operator Z_h.

    Returns shape (n_samples, 2) = [mean estimate, std across the n_shots
    single-shot parities].  The single-shot parity is +/-1 with NO spread for
    the ideal paired toric-code states (each shot already gives Z_h exactly),
    so mean==+/-1 and std==0; the std column is kept so the finite-shot sample
    cost still shows up in the resource ledger.  For noisy/perturbed states the
    std becomes non-zero and the mean is a genuine sample average.

    This is a NON-LOCAL (ring-sized) observable: for the toric-code logical
    states it equals +1 / -1 by sector, whereas every local reduced density
    matrix is label-independent.  Used only by the supplementary non-local arm
    of the QCNN-5 diagnostic; the primary local arm is unchanged.
    """
    data = np.asarray(states, dtype=np.complex128)
    if data.ndim == 1:
        data = data[None, :]
    if data.ndim != 2 or data.shape[1] != (1 << n_qubits):
        raise ValueError("states must have shape (n_samples, 2^n)")
    if n_shots < 1:
        raise ValueError("n_shots >= 1 is required")
    zh, _ = logical_z_masks(lx, ly)
    loop = [q for q in range(n_qubits) if (zh >> q) & 1]
    rng = np.random.default_rng(seed)
    dim = 1 << n_qubits
    out = np.empty((data.shape[0], 2), dtype=np.float64)
    for row, psi in enumerate(data):
        probs = np.abs(psi) ** 2
        draws = rng.choice(dim, size=n_shots, p=probs)
        parity = np.ones(draws.shape[0], dtype=np.float64)
        for q in loop:
            parity *= 1.0 - 2.0 * ((draws >> q) & 1)
        out[row, 0] = float(parity.mean())
        out[row, 1] = float(parity.std())
    return out


def local_pauli_features(states: np.ndarray, n_qubits: int) -> np.ndarray:
    """Single-qubit Pauli expectations [X_i, Y_i, Z_i] as a local baseline."""
    data = np.asarray(states, dtype=np.complex128)
    if data.ndim == 1:
        data = data[None, :]
    dim = 1 << n_qubits
    if data.shape[1] != dim:
        raise ValueError("state dimension mismatch")
    idx = np.arange(dim, dtype=np.int64)
    feats = np.empty((data.shape[0], 3 * n_qubits), dtype=np.float64)
    for sample, psi in enumerate(data):
        for i in range(n_qubits):
            bit = (idx >> i) & 1
            flip = idx ^ (1 << i)
            z = float(np.real(np.sum(np.abs(psi) ** 2 * (1 - 2 * bit))))
            x = float(np.real(np.vdot(psi, psi[flip])))
            y = float(np.imag(np.vdot(psi, psi[flip] * (2 * bit - 1))))
            base = 3 * i
            feats[sample, base : base + 3] = (x, y, z)
    return feats
