"""QCNN-5 sample-efficiency (idea 4) sweep runner.

Fixed data/total groups, same finite-shot data and same test groups.  Sweep
two axes:
  A. training-group count (sample axis)
  B. shots per sample per axis (measurement axis)
Report accuracy mean/std across seeds, label-permutation null mean and a
resource ledger (n_samples, shots, parameters, train time) per learner.

QCNN-6/10 diagnostic: ``--feature-arm`` switches the feature source for
CNN/QCNN/Ridge between the label-blind local single-qubit Pauli expectations
(default, v2 contract), the ring-sized logical-Z loop expectation (plus a
concatenation arm) and the isoTNS row X-string (``xrow``).  The quantum kernel
always uses the same full-basis histogram kernel in every arm.

Caching: within one run the generated datasets and finite-shot feature/kernel
bundles are cached by (seed, dataset, iso_*, noise, shots) in a plain dict, so
the train-group sweep of one (seed, shots) reuses the expensive xrow / Pauli
sampling instead of recomputing it in every cell.
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from toric_sector import (
    build_dataset,
    histogram_kernel_matrix,
    logical_z_shots,
    sample_pauli_shots,
)
from pilot_run import _accuracy, _ridge_scores, _split_groups
from compare_run import _permute_labels
from learning_baselines import ClassicCNN, QCNNWithPooling, SupervisedQuantumKernel
from equivariant_qcnn import EquivariantQCNN, NonlocalQCNN
from diagnose_input import build_isoTNS_state, xrow_shots


def _parse_int_list(value: str) -> List[int]:
    out: List[int] = []
    for part in value.split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    if not out:
        raise argparse.ArgumentTypeError("expected at least one integer")
    return out


def _build_iso_dataset(
    *,
    lx: int,
    ly: int,
    n_total_per_class: int,
    seed: int,
    g: float,
    label: str,
    iso_window: Optional[float] = None,
    iso_jitter: float = 0.0,
):
    """QCNN-10 iso dataset: isoTNS-path states from arXiv:2312.05079 W(g).

    Two label modes:
      sign      - g>0 vs g<0 at the same |g| ("SET sign" binary; the label
                  information sits only in 2x2 blocks / full row X strings,
                  local 1-qubit and 1x2 blocks are label blind)
      magnitude - two positive |g| values of the SAME sign: by default
                  (iso_window=None) the legacy pair g_lo=|g|/10,
                  g_hi=min(1, |g|+0.45); with ``iso_window`` set it is
                  g_lo=|g| and g_hi=|g|+iso_window (narrow windows give the
                  intermediate difficulty, see the 2026-12-25 calibration).
      ``iso_jitter`` > 0 perturbs each pair's g by a relative factor
      (1 + U(-j, j)) and rebuilds the states per pair, so different groups
      carry different quantum states (otherwise the n_train_groups axis is
      degenerate with more shots of the same state).

    Group ids: each pair is its own group so the test/train split stays
    group-disjoint as in the toric task.
    """
    from toric_sector import ToricSectorData
    if label not in ("sign", "magnitude"):
        raise ValueError("iso_label must be 'sign' or 'magnitude'")
    if iso_jitter < 0.0:
        raise ValueError("iso_jitter must be >= 0")
    nq = 2 * lx * ly
    states: List[np.ndarray] = []
    labels: List[int] = []
    groups: List[int] = []
    pairs_meta: List[List[float]] = []
    rng = np.random.default_rng(seed)
    if label == "sign":
        mag = float(abs(g))
        if mag <= 0.0 or mag * (1.0 - iso_jitter) <= 0.0:
            raise ValueError("iso_g magnitude (and mag*(1-jitter)) must be > 0 for sign")
        # Global orientation: label 0 is ONE fixed sector across the whole
        # dataset.  (Bug fixed 2026-12-25: per-pair coin flip used to bind label
        # 0 to g>0 in half the pairs and g<0 in the other half, making the label
        # mapping itself random and unlearnable.)
        label0_is_pos = bool(rng.random() < 0.5)
        for pair in range(n_total_per_class):
            m_pair = mag if iso_jitter == 0.0 else mag * float(rng.uniform(1.0 - iso_jitter, 1.0 + iso_jitter))
            psi_pos = build_isoTNS_state(lx, ly, m_pair)
            psi_neg = build_isoTNS_state(lx, ly, -m_pair)
            s0, s1 = (psi_pos, psi_neg) if label0_is_pos else (psi_neg, psi_pos)
            states.extend([s0, s1])
            labels.extend([0, 1])
            groups.extend([pair, pair])
            pairs_meta.append([m_pair])
        base_meta: Dict[str, object] = {
            "iso_g": float(g), "label0_sector": ("g>0" if label0_is_pos else "g<0"),
        }
    else:
        mag = float(abs(g))
        if iso_window is None:
            g_lo, g_hi = mag / 10.0, min(1.0, mag + 0.45)
        else:
            g_lo, g_hi = mag, mag + float(iso_window)
        if g_lo <= 0.0 or g_hi <= g_lo:
            raise ValueError(f"invalid magnitude window ({g_lo}, {g_hi})")
        for pair in range(n_total_per_class):
            for _attempt in range(100):
                if iso_jitter == 0.0:
                    a, b = g_lo, g_hi
                else:
                    a = g_lo * float(rng.uniform(1.0 - iso_jitter, 1.0 + iso_jitter))
                    b = g_hi * float(rng.uniform(1.0 - iso_jitter, 1.0 + iso_jitter))
                if 0.0 < a < b:
                    break
            else:
                raise ValueError("iso_jitter too large for the window: pairs overlap")
            psi_lo = build_isoTNS_state(lx, ly, a)
            psi_hi = build_isoTNS_state(lx, ly, b)
            states.extend([psi_lo, psi_hi])
            labels.extend([0, 1])
            groups.extend([pair, pair])
            pairs_meta.append([a, b])
        base_meta = {"iso_window": None if iso_window is None else float(iso_window)}
    meta: Dict[str, object] = {
        "dataset": "iso", "iso_label": label, "iso_jitter": float(iso_jitter),
        "n_groups": len(pairs_meta), "pairs": pairs_meta,
    }
    meta.update(base_meta)
    return (
        ToricSectorData(
            n_qubits=nq, lx=lx, ly=ly,
            states=np.asarray(states),
            labels=np.asarray(labels, dtype=np.int8),
            group_ids=np.asarray(groups, dtype=np.int32),
            stabilizer_residual=0.0,
            logical_z_residual=0.0,
            base_orthogonality=0.0,
        ),
        meta,
    )


def _dataset_cache_key(
    *,
    lx: int,
    ly: int,
    n_total_per_class: int,
    seed: int,
    noise: float,
    dataset: str,
    iso_g: float,
    iso_label: str,
    iso_window: Optional[float],
    iso_jitter: float,
) -> Tuple[object, ...]:
    """Cache key for one generated dataset (same key => identical data/states)."""
    return (
        "dataset", int(lx), int(ly), int(n_total_per_class), int(seed), float(noise),
        str(dataset), float(iso_g), str(iso_label),
        None if iso_window is None else float(iso_window), float(iso_jitter),
    )


def _load_dataset(
    cache: Dict[object, object],
    dkey: Tuple[object, ...],
    *,
    lx: int,
    ly: int,
    n_total_per_class: int,
    seed: int,
    noise: float,
    dataset: str,
    iso_g: float,
    iso_label: str,
    iso_window: Optional[float],
    iso_jitter: float,
):
    """Build or fetch one dataset; ``cache`` is a plain dict owned by the caller."""
    if dkey in cache:
        data, meta = cache[dkey]
        return data, copy.deepcopy(meta)
    if dataset == "toric":
        data = build_dataset(
            lx=lx, ly=ly, n_samples_per_class=n_total_per_class, seed=seed, noise=noise
        )
        meta = None
    elif dataset == "iso":
        data, meta = _build_iso_dataset(
            lx=lx, ly=ly, n_total_per_class=n_total_per_class,
            seed=seed, g=iso_g, label=iso_label,
            iso_window=iso_window, iso_jitter=iso_jitter,
        )
    else:
        raise ValueError(f"unknown dataset {dataset!r} (expected 'toric' or 'iso')")
    cache[dkey] = (data, meta)
    return data, copy.deepcopy(meta)


def _load_feature_bundle(
    cache: Dict[object, object],
    data,
    dkey: Tuple[object, ...],
    *,
    lx: int,
    ly: int,
    shots: int,
    seed: int,
    feature_arm: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (features (n, 3*nq), full-basis histogram kernel) with caching.

    Finite-shot Pauli sampling (which also yields the histogram kernel), the
    logical-Z loop and the xrow X-string means depend only on
    (dataset, shots, seed + 7), so across the train-group sweep of one
    (seed, shots) they are computed once and reused.
    """
    if feature_arm not in ("local", "nonlocal", "both", "xrow"):
        raise ValueError("feature_arm must be 'local', 'nonlocal', 'both' or 'xrow'")
    nq = data.n_qubits
    pauli_key = (dkey, "pauli", int(shots))
    if pauli_key in cache:
        f_local, kernel_all = cache[pauli_key]
    else:
        f_local, counts = sample_pauli_shots(data.states, nq, shots, seed + 7)
        kernel_all = histogram_kernel_matrix(counts, shots)
        cache[pauli_key] = (f_local, kernel_all)
    if feature_arm == "local":
        return f_local, kernel_all
    if feature_arm in ("nonlocal", "both"):
        nl_key = (dkey, "nonlocal", int(shots))
        if nl_key in cache:
            f_nonlocal = cache[nl_key]
        else:
            raw_nonlocal = logical_z_shots(data.states, nq, lx, ly, shots, seed + 7)
            # single-qubit Pauli slots (X=0, Y=0, Z=Z_h) so CNN/QCNN consume the
            # same (n, 3*nq) shape as the local arm.  Only the mean Z_h is used:
            # the shot std column is a constant 0 for ideal paired states and
            # would be zero-variance under standardization.
            f_nonlocal = np.zeros((data.states.shape[0], 3 * nq), dtype=np.float64)
            f_nonlocal[:, 2::3] = raw_nonlocal[:, 0:1]
            cache[nl_key] = f_nonlocal
        if feature_arm == "nonlocal":
            return f_nonlocal, kernel_all
        return np.concatenate([f_local, f_nonlocal], axis=1), kernel_all
    # feature_arm == "xrow"
    xrow_key = (dkey, "xrow", int(shots))
    if xrow_key in cache:
        f_all = cache[xrow_key]
    else:
        raw_xrow = xrow_shots(data.states, lx, ly, shots, seed + 7)
        f_all = np.zeros((data.states.shape[0], 3 * nq), dtype=np.float64)
        for y in range(ly):
            for x in range(lx):
                q = x + lx * y  # iso H-edge layout (diagnose_input.build_isoTNS_state)
                f_all[:, 3 * q] = raw_xrow[:, y]
        cache[xrow_key] = f_all
    return f_all, kernel_all


def _evaluate_cell(
    *,
    lx: int,
    ly: int,
    n_total_per_class: int,
    n_test_groups: int,
    n_train_groups: int,
    shots: int,
    seed: int,
    epochs: int,
    noise: float,
    feature_arm: str = "local",
    include_equivariant: bool = False,
    include_nonlocal: bool = False,
    dataset: str = "toric",
    iso_g: float = 0.5,
    iso_label: str = "sign",
    iso_window: Optional[float] = None,
    iso_jitter: float = 0.0,
    cache: Optional[Dict[object, object]] = None,
) -> Dict[str, object]:
    """Run one (train-groups, shots, seed) cell for all learners.

    ``feature_arm`` selects which finite-shot features CNN/QCNN/Ridge consume:
      local   - single-qubit Pauli (X,Y,Z) expectations (label-blind in this
                toric-code logical-sector task; QCNN-0~2 proved local RDMs are
                label independent).  Default, unchanged v2 口径.
      nonlocal - finite-shot expectation of the ring logical-Z operator Z_h
                (transport: a 6-edge loop product for 3x3).
      both    - local 3*n + nonlocal 1 feature concatenation.
      xrow    - finite-shot horizontal row X-string means <prod X_{hed}>
                placed in the X slots of each row's horizontal qubits
                (isoTNS SET-sign label carrier; non-local, diagnostic only).
    The quantum kernel always uses the same full-basis histograms (unchanged).
    ``cache``: optional plain dict reused across cells (dataset + feature bundle).
    """
    if feature_arm not in ("local", "nonlocal", "both", "xrow"):
        raise ValueError("feature_arm must be 'local', 'nonlocal', 'both' or 'xrow'")
    if cache is None:
        cache = {}
    dkey = _dataset_cache_key(
        lx=lx, ly=ly, n_total_per_class=n_total_per_class, seed=seed, noise=noise,
        dataset=dataset, iso_g=iso_g, iso_label=iso_label,
        iso_window=iso_window, iso_jitter=iso_jitter,
    )
    data, iso_meta = _load_dataset(
        cache, dkey, lx=lx, ly=ly, n_total_per_class=n_total_per_class,
        seed=seed, noise=noise, dataset=dataset, iso_g=iso_g,
        iso_label=iso_label, iso_window=iso_window, iso_jitter=iso_jitter,
    )
    f_all, kernel_all = _load_feature_bundle(
        cache, data, dkey, lx=lx, ly=ly, shots=shots, seed=seed,
        feature_arm=feature_arm,
    )

    groups = np.unique(data.group_ids)
    n_total_groups = len(groups)
    if n_train_groups < 1 or n_train_groups > n_total_groups - n_test_groups:
        raise ValueError(
            f"n_train_groups={n_train_groups} invalid for {n_total_groups} groups and "
            f"{n_test_groups} test groups"
        )
    _, test = _split_groups(data.group_ids, n_test_groups)
    test_groups = {int(g) for g in np.unique(data.group_ids[test])}
    train_groups = sorted(int(g) for g in groups if int(g) not in test_groups)[:n_train_groups]
    train_groups_set = set(train_groups)
    train_idx = np.array([i for i, g in enumerate(data.group_ids) if int(g) in train_groups_set], dtype=int)
    train = np.zeros(data.labels.shape, dtype=bool)
    train[train_idx] = True

    y_all = data.labels.astype(np.float64)
    y_tr, y_te = y_all[train_idx], y_all[test]
    y_perm = _permute_labels(y_tr, seed + 17)

    f_tr, f_te = f_all[train_idx], f_all[test]
    ridge_acc = _accuracy(y_te, _ridge_scores(f_tr, y_tr, f_te))
    ridge_null = _accuracy(y_te, _ridge_scores(f_tr, y_perm, f_te))

    results: Dict[str, Dict[str, object]] = {}
    learners = {
        "classic_cnn": ClassicCNN(),
        "qcnn_pooling": QCNNWithPooling(),
        "supervised_quantum_kernel": SupervisedQuantumKernel(),
    }
    if include_equivariant:
        learners["equivariant_qcnn"] = EquivariantQCNN()
    if include_nonlocal:
        learners["nonlocal_qcnn"] = NonlocalQCNN()
    for name, learner in learners.items():
        if name == "supervised_quantum_kernel":
            k_tr = kernel_all[np.ix_(train_idx, train_idx)]
            k_te = kernel_all[np.ix_(test, train_idx)]
            r = learner.fit_kernel(k_tr, y_tr, k_te)
            r_null = learner.fit_kernel(k_tr, y_perm, k_te)
        else:
            r = learner.fit(f_tr, y_tr, f_te, seed=seed, epochs=epochs)
            r_null = learner.fit(f_tr, y_perm, f_te, seed=seed + 17, epochs=epochs)
        results[name] = {
            "accuracy": float(_accuracy(y_te, r.scores_test)),
            "label_permutation_null_accuracy": float(_accuracy(y_te, r_null.scores_test)),
            "n_parameters": int(r.n_parameters),
            "train_time_sec": float(r.train_time_sec),
            "n_support_vectors": int(r.extra.get("n_support_vectors", 0)),
        }
    return {
        "n_train_groups": int(len(train_groups)),
        "n_train_samples": int(train_idx.size),
        "n_test_samples": int(test.size),
        "n_test_groups": int(len(test_groups)),
        "shots_per_axis_per_sample": int(shots),
        "seed": int(seed),
        "feature_arm": str(feature_arm),
        "dataset": str(dataset),
        "dataset_meta": iso_meta,
        "local_pauli_ridge": {
            "accuracy": float(ridge_acc),
            "label_permutation_null_accuracy": float(ridge_null),
        },
        "learners": results,
        "resource_ledger": {
            "n_train_samples": int(train_idx.size),
            "n_test_samples": int(test.size),
            "shots_per_axis_per_sample": int(shots),
            "total_shots": int(train_idx.size * 3 * shots),
        },
    }


def _aggregate(cells: List[Dict[str, object]]) -> Dict[str, object]:
    """Mean/std across seeds (and repeated runs) per learner for one sweep point."""
    out: Dict[str, object] = {
        "n_runs": len(cells),
        "local_pauli_ridge": {},
        "learners": {},
    }
    for key in ("accuracy", "label_permutation_null_accuracy"):
        vals = [c["local_pauli_ridge"][key] for c in cells]
        out["local_pauli_ridge"][key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=0)),
        }
    names = list(cells[0]["learners"].keys())
    for name in names:
        entry: Dict[str, object] = {}
        for key in ("accuracy", "label_permutation_null_accuracy", "n_parameters", "train_time_sec"):
            vals = [c["learners"][name][key] for c in cells]
            entry[key] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=0)),
            }
        out["learners"][name] = entry
    return out


def run(args: argparse.Namespace) -> int:
    t0 = time.time()
    seeds = _parse_int_list(args.seeds) if args.seeds else [args.seed]
    max_train_groups = int(args.n_samples_per_class) - int(args.n_test_groups)
    if max_train_groups < 1:
        raise ValueError("n_samples_per_class must exceed n_test_groups")
    raw_train_grid = _parse_int_list(args.n_train_groups) if args.n_train_groups else [2, 4, 5]
    train_group_grid = [n for n in raw_train_grid if 1 <= n <= max_train_groups]
    dropped = [n for n in raw_train_grid if n not in train_group_grid]
    if not train_group_grid:
        raise ValueError(
            f"no valid n_train_groups <= {max_train_groups} (got {raw_train_grid})"
        )
    shots_grid = _parse_int_list(args.shots_grid) if args.shots_grid else [args.shots]

    cells: List[Dict[str, object]] = []
    cache: Dict[object, object] = {}
    point_count = 0
    for shots in shots_grid:
        for n_tg in train_group_grid:
            point_count += 1
            if args.limit_points and point_count > args.limit_points:
                break
            for seed in seeds:
                cells.append(
                    _evaluate_cell(
                        lx=args.lx,
                        ly=args.ly,
                        n_total_per_class=args.n_samples_per_class,
                        n_test_groups=args.n_test_groups,
                        n_train_groups=n_tg,
                        shots=shots,
                        seed=seed,
                        epochs=args.epochs,
                        noise=args.noise,
                        feature_arm=args.feature_arm,
                        include_equivariant=bool(args.equivariant),
                        include_nonlocal=bool(getattr(args, "nonlocal", False)),
                        dataset=str(getattr(args, "dataset", "toric")),
                        iso_g=float(getattr(args, "iso_g", 0.5)),
                        iso_label=str(getattr(args, "iso_label", "sign")),
                        iso_window=(None if getattr(args, "iso_window", None) is None
                                    else float(args.iso_window)),
                        iso_jitter=float(getattr(args, "iso_jitter", 0.0)),
                        cache=cache,
                    )
                )
        if args.limit_points and point_count >= args.limit_points:
            break

    # Aggregate per (n_train_groups, shots) point.
    points: List[Dict[str, object]] = []
    for shots in shots_grid:
        for n_tg in train_group_grid:
            group = [
                c for c in cells
                if c["shots_per_axis_per_sample"] == shots and c["n_train_groups"] == n_tg
            ]
            if not group:
                continue
            agg = _aggregate(group)
            agg["n_train_groups"] = int(n_tg)
            agg["shots_per_axis_per_sample"] = int(shots)
            points.append(agg)

    summary = {
        "status": "ok",
        "task": "toric_sector_logical_sector",
        "note": "sample-efficiency smoke: tiny grids, not a model conclusion",
        "model": "toric_sector",
        "lx": int(args.lx),
        "ly": int(args.ly),
        "n_qubits": 2 * int(args.lx) * int(args.ly),
        "n_samples_per_class_total": int(args.n_samples_per_class),
        "n_test_groups": int(args.n_test_groups),
        "noise": float(args.noise),
        "epochs": int(args.epochs),
        "seeds": seeds,
        "train_group_grid": [int(p["n_train_groups"]) for p in points],
        "valid_n_train_groups_cap": int(max_train_groups),
        "n_train_groups_dropped": dropped,
        "shots_grid": sorted({int(p["shots_per_axis_per_sample"]) for p in points}),
        "limit_points": int(args.limit_points),
        "feature_arm": str(args.feature_arm),
        "dataset": str(getattr(args, "dataset", "toric")),
        "iso_g": float(getattr(args, "iso_g", 0.5)),
        "iso_label": str(getattr(args, "iso_label", "sign")),
        "iso_window": (None if getattr(args, "iso_window", None) is None else float(args.iso_window)),
        "iso_jitter": float(getattr(args, "iso_jitter", 0.0)),
        "include_equivariant": bool(args.equivariant),
        "include_nonlocal": bool(getattr(args, "nonlocal", False)),
        "input_setting": {
            "features_for_cnn_qcnn": {
                "local": "finite-shot single-qubit Pauli (X,Y,Z) expectations",
                "nonlocal": "finite-shot logical-Z loop (ring product) placed in Z slots",
                "both": "local Pauli (X,Y,Z) + logical-Z loop in the Z slots",
                "xrow": "finite-shot horizontal row X-string <prod X> means in X slots of row H edges",
            }[args.feature_arm],
            "features_for_kernel": "Bhattacharyya overlap of full X/Y/Z finite-shot histograms",
            "dataset_note": (
                "dataset=iso uses isoTNS (arXiv:2312.05079) W(g) states: "
                "sign = g>0 vs g<0 at same |g| (single-qubit features EXACTLY blind; label sits in "
                "row X strings / 2x2 block X marginals -> use --feature-arm xrow for sign); "
                "magnitude = low vs high |g| (narrow --iso-window for intermediate difficulty). "
                "PBC transcription of the paper's open-boundary plumbing rule; diagnostic only."
            ),
            "measurement_axes": ["X", "Y", "Z"],
            "feature_arm_note": (
                "feature_arm=nonlocal/both (logical-Z loop, ring product) and xrow (row X-string, "
                "lx-qubit product) are SUPPLEMENTARY non-local diagnostics: these operators carry "
                "the label directly and are NOT a fair CNN/QCNN advantage claim."
            ),
        },
        "points": points,
        "cells": cells,
        "cache_entries": len(cache),
        "elapsed_sec": round(time.time() - t0, 4),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
    }

    outdir = Path(args.output_dir).expanduser()
    if not outdir.is_absolute():
        outdir = Path(__file__).resolve().parent / outdir
    outdir.mkdir(parents=True, exist_ok=True)
    tag = f"qcnn5_efficiency_{args.lx}x{args.ly}_s{args.seed}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_json = outdir / f"{tag}.json"
    if out_json.exists():
        raise FileExistsError(f"refusing to overwrite: {out_json}")
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lx", type=int, default=3)
    p.add_argument("--ly", type=int, default=3)
    p.add_argument("--n-samples-per-class", type=int, default=8, help="total groups per class (train+test)")
    p.add_argument("--n-test-groups", type=int, default=3, help="fixed physical test groups (was 2; larger test set reduces rounding noise)")
    p.add_argument("--n-train-groups", default="2,4,5", help="comma list of training group counts (filtered to N_total-n_test)")
    p.add_argument("--shots", type=int, default=2048, help="fixed shots when shots-grid is empty")
    p.add_argument("--shots-grid", default="256,1024", help="comma list of shots per axis per sample")
    p.add_argument(
        "--nonlocal",
        action="store_true",
        help="QCNN-8: additionally train NonlocalQCNN (learnable pairwise interaction) alongside the other learners",
    )
    p.add_argument(
        "--equivariant",
        action="store_true",
        help="QCNN-7: additionally train EquivariantQCNN alongside the other learners",
    )
    p.add_argument(
        "--feature-arm",
        choices=("local", "nonlocal", "both", "xrow"),
        default="local",
        help="QCNN-6/10 diagnostic: CNN/QCNN/Ridge feature arm (local Pauli / logical-Z ring / both / row X-string); default local keeps the v2 contract",
    )
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--seeds", default="", help="comma list of seeds; overrides --seed")
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--dataset", choices=("toric", "iso"), default="toric",
                   help="QCNN-10: data source; toric = logical-sector dataset (default), iso = isoTNS W(g) path from arXiv:2312.05079")
    p.add_argument("--iso-g", type=float, default=0.5,
                   help="iso dataset: |g| of the SET sign pair (sign labelling) or ignored when --iso-label magnitude")
    p.add_argument("--iso-label", choices=("sign", "magnitude"), default="sign",
                   help="iso dataset label mode: sign (g>0 vs g<0 at same |g|) or magnitude (low vs high |g|)")
    p.add_argument("--iso-window", type=float, default=None,
                   help="iso magnitude narrow window: g_lo=|iso-g|, g_hi=|iso-g|+window (default None keeps legacy g/10 .. g+0.45)")
    p.add_argument("--iso-jitter", type=float, default=0.0,
                   help="iso per-pair relative g jitter: each pair draws g*(1+U(-j,j)) and rebuilds states (default 0 = identical pairs)")
    p.add_argument("--limit-points", type=int, default=0, help="debug: keep only first N grid points")
    p.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "results"))
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
