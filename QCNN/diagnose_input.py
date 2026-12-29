"""QCNN-10 input-replacement diagnostic (read-only with respect to experiments).

Why this exists: QCNN-5/6/7/8 showed that on the ideal toric-code logical
sector dataset every *local* observable is label independent (single-qubit
Pauli expectations are exactly 0, every 1- and 2-qubit RDM is identical across
labels, even every 1x1/1x2/2x1/2x2 vertex-block RDM is maximally mixed), while
the only label-carrying operator is the full non-contractible loop Z_h.  So
"equi-variant architecture" and "sample efficiency" never had a signal to
learn from.  This script probes three candidate INPUT REPLACEMENTS before any
network code is touched:

  A. common-noise baseline  (current build_dataset, noise>0): local features
     stay identical across labels because the SAME local Pauli string is
     applied to both sectors.
  B. independent-noise probe: two sectors each get their own random local
     Pauli noise; checks whether any small block becomes label dependent.
  C. isoTNS-path probe (arXiv:2312.05079, Liu/Shtengel/Pollmann): build the
     plumbing state from the 4x4 vertex weight matrix W(g) on a 3x3 torus
     (PBC) and probe (i) g>0 vs g<0 SET phases and (ii) g-magnitude / critical
     behaviour, using only cheap local observables (single-qubit X/Z, 1x2 and
     2x2 block products, loop products).

No learner is trained here and no existing experiment contract is changed.
Output: results/qcnn10_input_diag_<lx>x<ly>_<stamp>.json (refuses overwrite).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from toric_sector import (
    _apply_local_pauli_string,
    _apply_pauli,
    _build_logical_state,
    _measure_probabilities,
    build_dataset,
    local_rdm,
    logical_z_masks,
    region_sites,
)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _z_expect(psi: np.ndarray, nq: int, mask: int) -> float:
    idx = np.arange(1 << nq)
    par = 1.0 - 2.0 * (np.bitwise_count(idx & mask) & 1)
    return float(np.sum(np.abs(psi) ** 2 * par))


def _x_expect(psi: np.ndarray, nq: int, mask: int) -> float:
    """Exact <psi| prod_{q in mask} X_q |psi>."""
    x = _apply_pauli(psi, nq, mask, 0)
    return float(np.real(np.vdot(psi, x)))


def _marginal_diff(psi0: np.ndarray, psi1: np.ndarray, nq: int,
                   sites: Sequence[int], axis: int) -> float:
    """L1 distance between the two states' axis-basis marginals on `sites`."""
    idx = np.arange(1 << nq)
    key = np.zeros(1 << nq, dtype=np.int64)
    for pos, s in enumerate(sites):
        key |= ((idx >> s) & 1) << pos
    dim = 1 << len(sites)
    ms = []
    for psi in (psi0, psi1):
        p = _measure_probabilities(psi, nq, axis)
        ms.append(np.bincount(key, weights=p, minlength=dim))
    return float(np.sum(np.abs(ms[0] - ms[1])))


def _rmd_diff(psi0: np.ndarray, psi1: np.ndarray, nq: int,
              sites: Sequence[int]) -> float:
    return float(np.max(np.abs(local_rdm(psi0, nq, sites) - local_rdm(psi1, nq, sites))))


# ---------------------------------------------------------------------------
# A / B: ideal + noise probes on the paired logical-sector dataset
# ---------------------------------------------------------------------------

def probe_common_noise(lx: int, ly: int, seed: int, noise: float) -> Dict[str, object]:
    """Current build_dataset convention: same local Pauli string on both sectors."""
    d = build_dataset(lx=lx, ly=ly, n_samples_per_class=2, seed=seed, noise=noise)
    nq = d.n_qubits
    psi0, psi1 = d.states[0], d.states[1]
    blk = region_sites(lx, ly, 2, 1)
    zh, _ = logical_z_masks(lx, ly)
    idx = np.arange(1 << nq)
    p = np.abs(psi0) ** 2
    zq = [abs(float(np.sum(p * (1 - 2 * ((idx >> q) & 1))))) for q in range(nq)]
    return {
        "noise": noise,
        "max_abs_Z_single": max(zq),
        "Z_block_string_p0": _z_expect(psi0, nq, sum(1 << s for s in blk)),
        "Z_block_string_p1": _z_expect(psi1, nq, sum(1 << s for s in blk)),
        "block_rdm_diff": _rmd_diff(psi0, psi1, nq, blk),
        "X_marginal_L1_block": _marginal_diff(psi0, psi1, nq, blk, 0),
        "Z_marginal_L1_block": _marginal_diff(psi0, psi1, nq, blk, 2),
        "Z_h_expect": [_z_expect(psi0, nq, zh), _z_expect(psi1, nq, zh)],
    }


def probe_independent_noise(lx: int, ly: int, seed: int, p_err: float) -> Dict[str, object]:
    """Independent random local Pauli string per sector (not the same string)."""
    nq = 2 * lx * ly
    base0 = _build_logical_state(lx, ly, 1.0, 1.0)
    base1 = _build_logical_state(lx, ly, -1.0, 1.0)
    rng = np.random.default_rng(seed)

    def one(base):
        choices = np.where(rng.random(nq) < p_err, rng.integers(1, 4, size=nq), 0)
        return _apply_local_pauli_string(base, nq, choices)

    s0, s1 = one(base0), one(base1)
    blk = region_sites(lx, ly, 2, 1)
    zh, _ = logical_z_masks(lx, ly)
    idx = np.arange(1 << nq)
    p = np.abs(s0) ** 2
    zq = [abs(float(np.sum(p * (1 - 2 * ((idx >> q) & 1))))) for q in range(nq)]
    return {
        "p_err": p_err,
        "max_abs_Z_single": max(zq),
        "block_rdm_diff": _rmd_diff(s0, s1, nq, blk),
        "X_marginal_L1_block": _marginal_diff(s0, s1, nq, blk, 0),
        "Z_marginal_L1_block": _marginal_diff(s0, s1, nq, blk, 2),
        "Z_h_expect": [_z_expect(s0, nq, zh), _z_expect(s1, nq, zh)],
    }


# ---------------------------------------------------------------------------
# C: isoTNS-path probe (arXiv:2312.05079) on a PBC lx x ly torus
# ---------------------------------------------------------------------------

def isoTNS_weights(g: float) -> np.ndarray:
    """4x4 vertex weight matrix W(g), rows (left,down), cols (right,up)."""
    if abs(g) < 1e-12:
        g = 1e-12
    a = 1.0 / np.sqrt(1.0 + abs(g))
    b = np.sqrt(abs(g) / (1.0 + abs(g)))
    s = 1.0 if g > 0 else -1.0
    return np.array(
        [[a, 0.0, 0.0, s * b],
         [0.0, 1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), 0.0],
         [0.0, 1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), 0.0],
         [b, 0.0, 0.0, a]],
        dtype=np.float64,
    )


def build_isoTNS_state(lx: int, ly: int, g: float,
                       h_parity: int = 1, v_parity: int = 1) -> np.ndarray:
    """Plumbing isoTNS wavefunction on an lx x ly torus.

    Edge layout: H(x,y) horizontal edge at vertex (x,y), index x + lx*y;
    V(x,y) vertical edge at vertex (x,y), index lx*ly + x + lx*y.
    Vertex (x,y) sees left=H(x-1,y), down=V(x,y), right=H(x,y), up=V(x,y+1).
    FIXME(boundary): this is a PBC transcription of the plumbing rule; the
    paper explicitly constructs open-boundary isoTNS only.
    """
    nh = lx * ly
    nq = 2 * nh
    idx = np.arange(1 << nq)

    def hed(x, y):
        return (x % lx) + lx * (y % ly)

    def ved(x, y):
        return nh + (x % lx) + lx * (y % ly)

    W = isoTNS_weights(g)
    psi = np.ones(1 << nq, dtype=np.float64)
    for x in range(lx):
        for y in range(ly):
            l = (idx >> hed((x - 1) % lx, y)) & 1
            d = (idx >> ved(x, y)) & 1
            r = (idx >> hed(x, y)) & 1
            u = (idx >> ved(x, (y + 1) % ly)) & 1
            psi *= W[(l << 1) | d, (r << 1) | u]
    hloop = 0
    vloop = 0
    for x in range(lx):
        hloop |= 1 << hed(x, 0)
    for y in range(ly):
        vloop |= 1 << ved(0, y)
    ph = 1 - 2 * (np.bitwise_count(idx & hloop) & 1)
    pv = 1 - 2 * (np.bitwise_count(idx & vloop) & 1)
    psi = np.where((ph == h_parity) & (pv == v_parity), psi, 0.0)
    nrm = np.linalg.norm(psi)
    if nrm == 0:
        raise RuntimeError("isoTNS state has zero norm")
    return psi / nrm


def xrow_shots(
    states: np.ndarray, lx: int, ly: int, n_shots: int, seed: int
) -> np.ndarray:
    """Finite-shot estimates of the horizontal row X-string <prod_x X_{hed(x,y)}>.

    Layout matches ``build_isoTNS_state`` (H edges = x + lx*y, V edges =
    lx*ly + x + lx*y), NOT ``toric_sector.edge_h`` (which is interleaved and
    would pick wrong qubits).  Measurement: rotate every qubit to the X basis
    (``toric_sector._measure_probabilities`` with axis=0), draw n_shots full
    basis outcomes and multiply (1 - 2*bit) over the row's qubits.  Returns
    shape (n_samples, ly); row y=0 is the h-loop-constrained row and stays ~0.
    """
    from toric_sector import _measure_probabilities

    data = np.asarray(states, dtype=np.complex128)
    if data.ndim == 1:
        data = data[None, :]
    nh = lx * ly
    nq = 2 * nh
    if data.shape[1] != (1 << nq) or n_shots < 1:
        raise ValueError("states must be (n, 2^(2*lx*ly)) and n_shots >= 1")
    row_masks = [sum(1 << (x + lx * y) for x in range(lx)) for y in range(ly)]
    rng = np.random.default_rng(seed)
    out = np.empty((data.shape[0], ly), dtype=np.float64)
    for row, psi in enumerate(data):
        probs = _measure_probabilities(psi, nq, 0)
        draws = rng.choice(1 << nq, size=n_shots, p=probs)
        for y, m in enumerate(row_masks):
            val = np.ones(n_shots, dtype=np.int64)
            for q in range(nq):
                if (m >> q) & 1:
                    val *= 1 - 2 * ((draws >> q) & 1)
            out[row, y] = float(val.mean())
    return out


def probe_isoTNS(lx: int, ly: int) -> Dict[str, object]:
    nh = lx * ly
    nq = 2 * nh
    idx = np.arange(1 << nq)

    def hed(x, y):
        return (x % lx) + lx * (y % ly)

    def ved(x, y):
        return nh + (x % lx) + lx * (y % ly)

    blk = region_sites(lx, ly, 2, 1)  # 1x2 vertex block -> 4 edges
    blk_mask = sum(1 << s for s in blk)
    blk2 = region_sites(lx, ly, 2, 2)  # 2x2 vertex block -> 8 edges
    # disconnected subset: the horizontal edges of two rows (X_6 X_7 X_8 is
    # NOT one of region_sites' contiguous blocks; it is the full horizontal
    # row y=2 edge set).  Report both contiguous blocks and the X-row string.
    row_masks = [sum(1 << hed(x, y) for x in range(lx)) for y in range(ly)]
    hloop = 0
    for x in range(lx):
        hloop |= 1 << hed(x, 0)
    vloop = 0
    for y in range(ly):
        vloop |= 1 << ved(0, y)
    # X on horizontal edges of row y (all x): a horizontal row X-string.
    xrows = [sum(1 << hed(x, y) for x in range(lx)) for y in range(ly)]

    gs = [0.9, 0.5, 0.2, 0.05, 0.01, -0.01, -0.05, -0.2, -0.5, -0.9]
    rows = []
    states = {}
    for g in gs:
        psi = build_isoTNS_state(lx, ly, g)
        states[g] = psi
        p = np.abs(psi) ** 2
        zq = [abs(float(np.sum(p * (1 - 2 * ((idx >> q) & 1))))) for q in range(nq)]
        rows.append({
            "g": g,
            "overlap_with_g1": float(abs(np.vdot(psi, build_isoTNS_state(lx, ly, 1.0)))),
            "max_abs_Z_single": max(zq),
            "Z_1x2_block": _z_expect(psi, nq, blk_mask),
            "X_1x2_block": _x_expect(psi, nq, blk_mask),
            "Z_h_loop": _z_expect(psi, nq, hloop),
            "Z_v_loop": _z_expect(psi, nq, vloop),
            "X_row_strings": [_x_expect(psi, nq, m) for m in xrows],
        })
    # nominal g>0 vs g<0 "SET sign" comparison: same |g|, only sign differs.
    pairs = []
    for mag in (0.9, 0.5, 0.2, 0.05):
        p_pos, p_neg = states[mag], states[-mag]
        pairs.append({
            "abs_g": mag,
            "overlap": float(abs(np.vdot(p_pos, p_neg))),
            "block_rdm_diff_1x2": _rmd_diff(p_pos, p_neg, nq, blk),
            "block_rdm_diff_2x2": _rmd_diff(p_pos, p_neg, nq, blk2),
            "X_marginal_L1_1x2": _marginal_diff(p_pos, p_neg, nq, blk, 0),
            "X_marginal_L1_2x2": _marginal_diff(p_pos, p_neg, nq, blk2, 0),
            "Z_marginal_L1_2x2": _marginal_diff(p_pos, p_neg, nq, blk2, 2),
            "X_row_string_diff": [
                abs(_x_expect(p_pos, nq, m) - _x_expect(p_neg, nq, m)) for m in xrows
            ],
            "same_Z_basis_probs": bool(np.allclose(np.abs(p_pos) ** 2, np.abs(p_neg) ** 2)),
        })
    return {
        "lx": lx,
        "ly": ly,
        "n_qubits": nq,
        "note": "PBC transcription of the paper's open-boundary plumbing construction; checks wiring only",
        "g_scan": rows,
        "sign_pairs": pairs,
    }


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def run(args) -> int:
    t0 = time.time()
    out = {
        "status": "ok",
        "task": "qcnn10_input_diagnostic",
        "note": "diagnostic only: no learner is trained; NOT a model conclusion",
        "lx": args.lx, "ly": args.ly, "seed": args.seed,
        "partA_common_noise": probe_common_noise(args.lx, args.ly, args.seed, args.noise),
        "partA_zero_noise": probe_common_noise(args.lx, args.ly, args.seed, 0.0),
        "partB_independent_noise": [
            probe_independent_noise(args.lx, args.ly, args.seed + k, p)
            for k, p in enumerate((0.05, 0.2))
        ],
        "partC_isoTNS": probe_isoTNS(args.lx, args.ly),
        "elapsed_sec": float(time.time() - t0),
    }
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    tag = f"qcnn10_input_diag_{args.lx}x{args.ly}_s{args.seed}_{time.strftime('%Y%m%d_%H%M%S')}"
    path = outdir / f"{tag}.json"
    if path.exists():
        raise FileExistsError(f"refusing to overwrite: {path}")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lx", type=int, default=3)
    p.add_argument("--ly", type=int, default=3)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--noise", type=float, default=0.2)
    p.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "results"))
    return p


if __name__ == "__main__":
    raise SystemExit(run(build_argparser().parse_args()))
