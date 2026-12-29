"""QCNN-11: post-QCNN-10 comparison — classic CNN / classical baselines / quantum kernels / k-means.

Same finite-shot feature contract as ``efficiency_run.py`` (default ``--feature-arm xrow``
for the isoTNS SET-sign task), plus the three explicit kernel routes and unsupervised
clustering:

  supervised   : feature_ridge (ridge on the finite-shot features), classic_cnn,
                 qcnn_pooling (+ optional equivariant_qcnn / nonlocal_qcnn),
                 classical_rbf_svm, classical_knn,
                 histogram_kernel_svm   (degenerate control, explains the old 0.50),
                 fidelity_kernel_svm_exact        (statevector oracle upper bound),
                 fidelity_kernel_svm_swap{shots}  (shot-based swap-test kernel)
  unsupervised : classical_kmeans_features, kernel_kmeans_exact,
                 kernel_kmeans_swap{shots}   (clustering is transductive on all samples;
                 metrics = Hungarian purity / ARI / NMI; no label permutation null
                 because clustering never sees labels)
  diagnostics  : kernel spectrum / effective rank / within-between overlap (D11),
                 resource ledger (D4/D5) and full label-permutation null (D6).

Dimensions map (QCNN10_sign_xrow_收尾对照.md "下一阶段对比维度清单"):
  D1 accuracy, D2 train-sample efficiency (--n-train-groups),
  D3 shot budgets (--shots-grid feature shots, --swap-shots-grid swap-test shots),
  D4 parameters/support vectors/centroids, D5 timing ledger, D6 seeds + null,
  D7 optional --include-equivariant/--include-nonlocal, D8 shared input + xrow note,
  D9 --noise / --iso-jitter, D10 clustering quality, D11 kernel diagnostics;
  D12 (lattice-size scaling) deliberately not attempted.

Usage (formal proposal defaults already set):
  py -3.13 kernel_compare.py --output-dir results/qcnn11_formal_g01_jitter03
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from pilot_run import _accuracy, _ridge_scores, _split_groups
from compare_run import _permute_labels
from learning_baselines import ClassicCNN, QCNNWithPooling
from equivariant_qcnn import EquivariantQCNN, NonlocalQCNN
from efficiency_run import (
    _dataset_cache_key,
    _load_dataset,
    _load_feature_bundle,
    _parse_int_list,
)
from quantum_kernel_tools import (
    classical_kmeans,
    clustering_metrics,
    fidelity_kernel_matrix,
    fit_kernel_svm,
    kernel_diagnostics,
    kernel_kmeans,
    signed_accuracy,
    swap_test_fidelity_matrix,
)


# --------------------------------------------------------------------------- #
# Classical baselines (same finite-shot feature matrix as CNN/QCNN/Ridge)
# --------------------------------------------------------------------------- #

def _standardize_train_apply(x_train: np.ndarray, x_apply: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Standardize with train mean/std; constant columns (sd <= 1e-12) become 0."""
    x_train = np.asarray(x_train, dtype=np.float64)
    x_apply = np.asarray(x_apply, dtype=np.float64)
    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0)
    mask = sd > 1e-12
    tr = np.zeros_like(x_train)
    ap = np.zeros_like(x_apply)
    if np.any(mask):
        tr[:, mask] = (x_train[:, mask] - mu[mask]) / sd[mask]
        ap[:, mask] = (x_apply[:, mask] - mu[mask]) / sd[mask]
    return tr, ap


def _fit_rbf_svm(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray) -> Dict[str, object]:
    from sklearn.svm import SVC

    t0 = time.time()
    clf = SVC(kernel="rbf", C=1.0, gamma="scale")
    clf.fit(x_tr, y_tr)
    scores = np.asarray(clf.decision_function(x_te), dtype=np.float64).reshape(-1)
    n_sv = int(len(clf.support_))
    return {
        "scores_test": scores,
        "n_support_vectors": n_sv,
        "n_parameters": int(n_sv * (x_tr.shape[1] + 1)),
        "train_time_sec": float(time.time() - t0),
    }


def _fit_knn(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, k: int) -> Dict[str, object]:
    from sklearn.neighbors import KNeighborsClassifier

    t0 = time.time()
    k_eff = max(1, min(int(k), int(y_tr.size)))
    clf = KNeighborsClassifier(n_neighbors=k_eff)
    clf.fit(x_tr, y_tr.astype(int))
    pred = clf.predict(x_te)
    return {
        "pred": pred,
        "n_support_vectors": 0,
        "n_parameters": int(y_tr.size * x_tr.shape[1]),
        "train_time_sec": float(time.time() - t0),
        "k_effective": int(k_eff),
    }


# --------------------------------------------------------------------------- #
# One sweep cell
# --------------------------------------------------------------------------- #

def _evaluate_cell(
    *,
    lx: int,
    ly: int,
    n_total_per_class: int,
    n_test_groups: int,
    n_train_groups: int,
    shots: int,
    swap_shots: int,
    seed: int,
    epochs: int,
    noise: float,
    feature_arm: str = "xrow",
    include_equivariant: bool = False,
    include_nonlocal: bool = False,
    knn_k: int = 3,
    dataset: str = "iso",
    iso_g: float = 0.1,
    iso_label: str = "sign",
    iso_window: Optional[float] = None,
    iso_jitter: float = 0.3,
    n_clusters: int = 2,
    cache: Optional[Dict[object, object]] = None,
) -> Dict[str, object]:
    """Run one (Gtr, shots, swap_shots, seed) cell for all supervised/unsupervised learners."""
    if feature_arm not in ("local", "nonlocal", "both", "xrow"):
        raise ValueError("feature_arm must be 'local', 'nonlocal', 'both' or 'xrow'")
    if int(shots) < 1:
        raise ValueError("shots must be >= 1")
    if int(swap_shots) < 0:
        raise ValueError("swap_shots must be >= 0 (0 = exact fidelity oracle)")
    if cache is None:
        cache = {}

    dkey = _dataset_cache_key(
        lx=lx, ly=ly, n_total_per_class=n_total_per_class, seed=seed, noise=noise,
        dataset=dataset, iso_g=iso_g, iso_label=iso_label,
        iso_window=iso_window, iso_jitter=iso_jitter,
    )
    t0 = time.time()
    data, iso_meta = _load_dataset(
        cache, dkey, lx=lx, ly=ly, n_total_per_class=n_total_per_class,
        seed=seed, noise=noise, dataset=dataset, iso_g=iso_g,
        iso_label=iso_label, iso_window=iso_window, iso_jitter=iso_jitter,
    )
    dataset_sec = time.time() - t0

    t0 = time.time()
    f_all, kernel_hist = _load_feature_bundle(
        cache, data, dkey, lx=lx, ly=ly, shots=shots, seed=seed, feature_arm=feature_arm,
    )
    feature_sec = time.time() - t0

    nq = data.n_qubits
    n_samples = int(data.states.shape[0])
    groups = np.unique(data.group_ids)
    if n_train_groups < 1 or n_train_groups > len(groups) - n_test_groups:
        raise ValueError(
            f"n_train_groups={n_train_groups} invalid for {len(groups)} groups and "
            f"{n_test_groups} test groups"
        )
    _, test = _split_groups(data.group_ids, n_test_groups)
    test_groups = {int(g) for g in np.unique(data.group_ids[test])}
    train_groups = sorted(int(g) for g in groups if int(g) not in test_groups)[:n_train_groups]
    train_group_set = set(train_groups)
    train_idx = np.array(
        [i for i, g in enumerate(data.group_ids) if int(g) in train_group_set], dtype=int
    )
    y_all = data.labels.astype(np.float64)
    y_tr, y_te = y_all[train_idx], y_all[test]
    y_perm = _permute_labels(y_tr, seed + 17)
    f_tr, f_te = f_all[train_idx], f_all[test]

    learners: Dict[str, Dict[str, object]] = {}

    # D1/D2/D4/D5: ridge on the same finite-shot features
    t0 = time.time()
    ridge_scores = _ridge_scores(f_tr, y_tr, f_te)
    ridge_null = _ridge_scores(f_tr, y_perm, f_te)
    ridge_time = time.time() - t0
    learners["feature_ridge"] = {
        "accuracy": float(_accuracy(y_te, ridge_scores)),
        "label_permutation_null_accuracy": float(_accuracy(y_te, ridge_null)),
        "n_parameters": int(f_tr.shape[1]),
        "train_time_sec": float(ridge_time),
        "n_support_vectors": 0,
    }

    # neural learners on the same features (standardize happens inside fit)
    nn_learners: Dict[str, object] = {
        "classic_cnn": ClassicCNN(),
        "qcnn_pooling": QCNNWithPooling(),
    }
    if include_equivariant:
        nn_learners["equivariant_qcnn"] = EquivariantQCNN()
    if include_nonlocal:
        nn_learners["nonlocal_qcnn"] = NonlocalQCNN()
    for name, learner in nn_learners.items():
        r = learner.fit(f_tr, y_tr, f_te, seed=seed, epochs=epochs)
        r_null = learner.fit(f_tr, y_perm, f_te, seed=seed + 17, epochs=epochs)
        learners[name] = {
            "accuracy": float(_accuracy(y_te, r.scores_test)),
            "label_permutation_null_accuracy": float(_accuracy(y_te, r_null.scores_test)),
            "n_parameters": int(r.n_parameters),
            "train_time_sec": float(r.train_time_sec),
            "n_support_vectors": int(r.extra.get("n_support_vectors", 0)),
        }

    # classical baselines on the same standardized finite-shot features
    x_tr_std, x_te_std = _standardize_train_apply(f_tr, f_te)
    s = _fit_rbf_svm(x_tr_std, y_tr, x_te_std)
    s_null = _fit_rbf_svm(x_tr_std, y_perm, x_te_std)
    learners["classical_rbf_svm"] = {
        "accuracy": float(signed_accuracy(y_te, s["scores_test"])),
        "label_permutation_null_accuracy": float(signed_accuracy(y_te, s_null["scores_test"])),
        "n_parameters": int(s["n_parameters"]),
        "train_time_sec": float(s["train_time_sec"] + s_null["train_time_sec"]),
        "n_support_vectors": int(s["n_support_vectors"]),
    }
    kn = _fit_knn(x_tr_std, y_tr, x_te_std, knn_k)
    kn_null = _fit_knn(x_tr_std, y_perm, x_te_std, knn_k)
    learners["classical_knn"] = {
        "accuracy": float(np.mean(kn["pred"] == y_te.astype(int))),
        "label_permutation_null_accuracy": float(np.mean(kn_null["pred"] == y_te.astype(int))),
        "n_parameters": int(kn["n_parameters"]),
        "train_time_sec": float(kn["train_time_sec"] + kn_null["train_time_sec"]),
        "n_support_vectors": 0,
    }

    # kernels: exact fidelity (oracle), histogram (degenerate control), swap-test (shot-based)
    t0 = time.time()
    k_exact = fidelity_kernel_matrix(data.states)
    exact_kernel_sec = time.time() - t0
    kernel_diag: Dict[str, Dict[str, object]] = {
        "exact": kernel_diagnostics(k_exact, data.labels),
        "histogram": kernel_diagnostics(kernel_hist, data.labels),
    }

    # degenerate histogram control (explains the old 0.500 column)
    h = fit_kernel_svm(
        kernel_hist[np.ix_(train_idx, train_idx)], y_tr, kernel_hist[np.ix_(test, train_idx)]
    )
    h_null = fit_kernel_svm(
        kernel_hist[np.ix_(train_idx, train_idx)], y_perm, kernel_hist[np.ix_(test, train_idx)]
    )
    learners["histogram_kernel_svm"] = {
        "accuracy": float(signed_accuracy(y_te, h["scores_test"])),
        "label_permutation_null_accuracy": float(signed_accuracy(y_te, h_null["scores_test"])),
        "n_parameters": int(h["n_parameters"]),
        "train_time_sec": float(h["train_time_sec"] + h_null["train_time_sec"]),
        "n_support_vectors": int(h["n_support_vectors"]),
    }

    # exact fidelity kernel SVM (oracle upper bound)
    ex = fit_kernel_svm(
        k_exact[np.ix_(train_idx, train_idx)], y_tr, k_exact[np.ix_(test, train_idx)]
    )
    ex_null = fit_kernel_svm(
        k_exact[np.ix_(train_idx, train_idx)], y_perm, k_exact[np.ix_(test, train_idx)]
    )
    learners["fidelity_kernel_svm_exact"] = {
        "accuracy": float(signed_accuracy(y_te, ex["scores_test"])),
        "label_permutation_null_accuracy": float(signed_accuracy(y_te, ex_null["scores_test"])),
        "n_parameters": int(ex["n_parameters"]),
        "train_time_sec": float(ex["train_time_sec"] + ex_null["train_time_sec"]),
        "n_support_vectors": int(ex["n_support_vectors"]),
    }

    swap_kernel_sec = 0.0
    k_swap = None
    if int(swap_shots) > 0:
        t0 = time.time()
        k_swap = swap_test_fidelity_matrix(k_exact, int(swap_shots), seed + 23)
        swap_kernel_sec = time.time() - t0
        kernel_diag[f"swap{int(swap_shots)}"] = kernel_diagnostics(k_swap, data.labels)
        sw = fit_kernel_svm(
            k_swap[np.ix_(train_idx, train_idx)], y_tr, k_swap[np.ix_(test, train_idx)]
        )
        sw_null = fit_kernel_svm(
            k_swap[np.ix_(train_idx, train_idx)], y_perm, k_swap[np.ix_(test, train_idx)]
        )
        learners[f"fidelity_kernel_svm_swap{int(swap_shots)}"] = {
            "accuracy": float(signed_accuracy(y_te, sw["scores_test"])),
            "label_permutation_null_accuracy": float(signed_accuracy(y_te, sw_null["scores_test"])),
            "n_parameters": int(sw["n_parameters"]),
            "train_time_sec": float(sw["train_time_sec"] + sw_null["train_time_sec"]),
            "n_support_vectors": int(sw["n_support_vectors"]),
        }

    # unsupervised clustering (D10): transductive on ALL samples, labels never used
    clustering: Dict[str, Dict[str, object]] = {}

    km = classical_kmeans(f_all, n_clusters=n_clusters, seed=seed, n_init=10)
    cm = clustering_metrics(data.labels, km["labels"])
    clustering["classical_kmeans_features"] = {
        "purity": cm["purity"], "ari": cm["ari"], "nmi": cm["nmi"],
        "n_parameters": int(km["n_parameters"]),
        "train_time_sec": float(km["train_time_sec"]),
    }
    kk = kernel_kmeans(k_exact, n_clusters=n_clusters, seed=seed, n_init=10)
    cm = clustering_metrics(data.labels, kk["labels"])
    clustering["kernel_kmeans_exact"] = {
        "purity": cm["purity"], "ari": cm["ari"], "nmi": cm["nmi"],
        "n_parameters": int(kk["n_parameters"]),
        "train_time_sec": float(kk["train_time_sec"]),
    }
    if k_swap is not None:
        kk = kernel_kmeans(k_swap, n_clusters=n_clusters, seed=seed, n_init=10)
        cm = clustering_metrics(data.labels, kk["labels"])
        clustering[f"kernel_kmeans_swap{int(swap_shots)}"] = {
            "purity": cm["purity"], "ari": cm["ari"], "nmi": cm["nmi"],
            "n_parameters": int(kk["n_parameters"]),
            "train_time_sec": float(kk["train_time_sec"]),
        }

    n_pairs = n_samples * (n_samples - 1) // 2
    return {
        "n_train_groups": int(len(train_groups)),
        "n_train_samples": int(train_idx.size),
        "n_test_samples": int(test.size),
        "n_test_groups": int(len(test_groups)),
        "shots_per_axis_per_sample": int(shots),
        "swap_test_shots": int(swap_shots),
        "seed": int(seed),
        "feature_arm": str(feature_arm),
        "dataset": str(dataset),
        "dataset_meta": iso_meta,
        "learners": learners,
        "clustering": clustering,
        "kernel_diagnostics": kernel_diag,
        "resource_ledger": {
            "n_qubits": int(nq),
            "n_train_samples": int(train_idx.size),
            "n_test_samples": int(test.size),
            "shots_per_axis_per_sample": int(shots),
            "total_feature_shots": int(train_idx.size * 3 * int(shots)),
            "swap_test_shots_per_pair": int(swap_shots),
            "n_swap_pairs_all_samples": int(n_pairs) if int(swap_shots) > 0 else 0,
            "n_swap_measurements_all_samples": int(n_pairs * int(swap_shots)) if int(swap_shots) > 0 else 0,
        },
        "timing": {
            "dataset_sec": round(float(dataset_sec), 4),
            "feature_sec": round(float(feature_sec), 4),
            "exact_kernel_sec": round(float(exact_kernel_sec), 4),
            "swap_kernel_sec": round(float(swap_kernel_sec), 4),
        },
    }


# --------------------------------------------------------------------------- #
# Aggregation & runner
# --------------------------------------------------------------------------- #

def _aggregate(cells: List[Dict[str, object]]) -> Dict[str, object]:
    out: Dict[str, object] = {"n_runs": len(cells), "learners": {}, "clustering": {}}
    for name in cells[0]["learners"]:
        entry: Dict[str, object] = {}
        for key in ("accuracy", "label_permutation_null_accuracy", "n_parameters",
                    "train_time_sec", "n_support_vectors"):
            vals = [float(c["learners"][name].get(key, 0.0)) for c in cells]
            entry[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0))}
        out["learners"][name] = entry
    for name in cells[0]["clustering"]:
        entry = {}
        for key in ("purity", "ari", "nmi", "n_parameters", "train_time_sec"):
            vals = [float(c["clustering"][name].get(key, 0.0)) for c in cells]
            entry[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0))}
        out["clustering"][name] = entry
    return out


def _n80_interpolate(
    xs: Sequence[float], accs: Sequence[float], target: float = 0.8
) -> Dict[str, object]:
    """Budget at which the seed-mean accuracy first reaches ``target``.

    Budgets must be positive; duplicate budgets are averaged.  Crossing points
    are linearly interpolated in ``log10(budget)``.  ``flag`` records whether
    the result is interpolated, already above target at the smallest grid
    point (right-censored, N80 <= min grid) or never reached.
    """
    pairs: Dict[float, List[float]] = {}
    for x, a in zip(xs, accs):
        x = float(x)
        if x <= 0:
            continue
        pairs.setdefault(x, []).append(float(a))
    if not pairs:
        return {"n80": None, "flag": "no_positive_budget_points",
                "grid_budget": [], "grid_accuracy": []}
    gx = sorted(pairs)
    ga = [float(np.mean(pairs[x])) for x in gx]
    info = {"grid_budget": gx, "grid_accuracy": [round(v, 6) for v in ga]}
    if max(ga) < target:
        return {"n80": None, "flag": "not_reached", **info}
    if ga[0] >= target:
        return {"n80": gx[0], "flag": "at_or_below_min_grid", **info}
    for i in range(1, len(gx)):
        if ga[i] >= target:
            a0, a1 = ga[i - 1], ga[i]
            frac = (target - a0) / (a1 - a0) if a1 > a0 else 0.0
            frac = min(1.0, max(0.0, frac))
            logx = np.log10(gx[i - 1]) + frac * (np.log10(gx[i]) - np.log10(gx[i - 1]))
            return {"n80": float(10.0 ** logx), "flag": "interpolated",
                    "bracket": [gx[i - 1], gx[i]], **info}
    return {"n80": None, "flag": "not_reached", **info}


def _compute_n80(points: List[Dict[str, object]], target: float = 0.8) -> Dict[str, object]:
    """N80 transition-budget summary over the points of one run (QCNN-11).

    Each learner gets a budget axis: feature learners use
    ``shots_per_axis_per_sample``; the shot-based swap kernel family is merged
    across ``fidelity_kernel_svm_swap{k}`` names and uses ``swap_test_shots``
    (per pair).  Gtr is kept fixed (N80 is a D3 shot-efficiency scalar at a
    given D2 training-set size).  ``total_train_measurements`` converts the
    budget to training measurement counts: feature arm
    ``n_train * 3 * shots`` (same convention as ``resource_ledger``), swap arm
    ``C(n_train, 2) * swap_shots``.  The exact fidelity kernel is a statevector
    oracle with no shot budget and is reported as not applicable.
    """
    if not points:
        return {"target": target, "by_learner": {},
                "note": "no points in this run"}
    swap_family = "fidelity_kernel_svm_swap"
    names = set()
    for p in points:
        for name in p.get("learners", {}):
            names.add(swap_family if name.startswith(swap_family) else name)
    gtrs = sorted({int(p["n_train_groups"]) for p in points})
    by_learner: Dict[str, Dict[str, object]] = {}
    for name in sorted(names):
        per_gtr: Dict[str, object] = {}
        for g in gtrs:
            xs: List[float] = []
            accs: List[float] = []
            n_train = 0
            for p in points:
                if int(p["n_train_groups"]) != g:
                    continue
                n_train = int(p.get("n_train_samples", 0))
                if name == swap_family:
                    if int(p.get("swap_test_shots", 0)) <= 0:
                        continue
                    matches = [(k, v) for k, v in p["learners"].items()
                               if k.startswith(swap_family)]
                    if not matches:
                        continue
                    v = matches[0][1]
                    x = int(p["swap_test_shots"])
                else:
                    if name not in p["learners"]:
                        continue
                    v = p["learners"][name]
                    x = int(p["shots_per_axis_per_sample"])
                xs.append(x)
                accs.append(float(v["accuracy"]["mean"]))
            if name == "fidelity_kernel_svm_exact":
                per_gtr[str(g)] = {
                    "n80": None,
                    "flag": "not_applicable_statevector_oracle",
                    "accuracy_mean": None if not accs else float(np.mean(accs)),
                    "n_train_samples": n_train,
                    "budget_unit": "statevector_oracle_no_shots",
                }
                continue
            r = _n80_interpolate(xs, accs, target)
            r["n_train_samples"] = n_train
            n80 = r.get("n80")
            r["budget_unit"] = ("swap_test_shots_per_pair" if name == swap_family
                                else "feature_shots_per_sample_per_axis")
            if n80 is not None and n_train > 0:
                if name == swap_family:
                    r["total_train_measurements"] = float(
                        n_train * (n_train - 1) / 2.0 * float(n80))
                else:
                    r["total_train_measurements"] = float(n_train * 3.0 * float(n80))
            else:
                r["total_train_measurements"] = None
            per_gtr[str(g)] = r
        by_learner[name] = per_gtr
    return {
        "target": float(target),
        "by_learner": by_learner,
        "note": (
            "N80 = smallest shot budget at which the seed-mean accuracy first "
            "reaches target (linear interpolation in log10(budget), fixed Gtr). "
            "Feature learners use shots_per_axis_per_sample; shot-based swap "
            "kernels merge swap{k} names and use swap_test_shots per pair. "
            "total_train_measurements = n_train*3*shots (features, as in "
            "resource_ledger) or C(n_train,2)*swap_shots (swap). Coarse grids "
            "right/left-censor N80 (see flag); the exact fidelity kernel is a "
            "statevector oracle (no shot budget). Clustering has no N80 (D10 "
            "purity/ARI is a separate axis)."
        ),
    }


def run(args: argparse.Namespace) -> int:
    t0 = time.time()
    seeds = _parse_int_list(args.seeds) if args.seeds else [args.seed]
    max_train_groups = int(args.n_samples_per_class) - int(args.n_test_groups)
    if max_train_groups < 1:
        raise ValueError("n_samples_per_class must exceed n_test_groups")
    raw_train_grid = _parse_int_list(args.n_train_groups) if args.n_train_groups else [2, 4, 8]
    train_group_grid = [n for n in raw_train_grid if 1 <= n <= max_train_groups]
    dropped = [n for n in raw_train_grid if n not in train_group_grid]
    if not train_group_grid:
        raise ValueError(f"no valid n_train_groups <= {max_train_groups} (got {raw_train_grid})")
    shots_grid = _parse_int_list(args.shots_grid)
    swap_grid = _parse_int_list(args.swap_shots_grid)
    if any(s < 1 for s in shots_grid):
        raise ValueError("all --shots-grid entries must be >= 1")
    if any(s < 0 for s in swap_grid):
        raise ValueError("all --swap-shots-grid entries must be >= 0 (0 = exact oracle)")

    cache: Dict[object, object] = {}
    cells: List[Dict[str, object]] = []
    point_count = 0
    for swap_shots in swap_grid:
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
                            swap_shots=swap_shots,
                            seed=seed,
                            epochs=args.epochs,
                            noise=args.noise,
                            feature_arm=args.feature_arm,
                            include_equivariant=bool(args.include_equivariant),
                            include_nonlocal=bool(args.include_nonlocal),
                            knn_k=int(args.knn_k),
                            dataset=args.dataset,
                            iso_g=float(args.iso_g),
                            iso_label=args.iso_label,
                            iso_window=(None if args.iso_window is None else float(args.iso_window)),
                            iso_jitter=float(args.iso_jitter),
                            n_clusters=int(args.n_clusters),
                            cache=cache,
                        )
                    )
            if args.limit_points and point_count >= args.limit_points:
                break
        if args.limit_points and point_count >= args.limit_points:
            break

    points: List[Dict[str, object]] = []
    for swap_shots in swap_grid:
        for shots in shots_grid:
            for n_tg in train_group_grid:
                group = [
                    c for c in cells
                    if c["swap_test_shots"] == swap_shots
                    and c["shots_per_axis_per_sample"] == shots
                    and c["n_train_groups"] == n_tg
                ]
                if not group:
                    continue
                agg = _aggregate(group)
                agg["n_train_groups"] = int(n_tg)
                agg["n_train_samples"] = int(group[0]["n_train_samples"])
                agg["shots_per_axis_per_sample"] = int(shots)
                agg["swap_test_shots"] = int(swap_shots)
                points.append(agg)

    summary = {
        "status": "ok",
        "task": "iso_kernel_comparison",
        "model": "isoTNS W(g) (arXiv:2312.05079) on 3x3 PBC transcription",
        "note": ("QCNN-11 comparison: classic CNN/QCNN/ridge vs classical baselines vs "
                 "quantum kernels (exact oracle / shot-based swap test / degenerate histogram) "
                 "and k-means clustering; see input_setting.dimension_map"),
        "lx": int(args.lx),
        "ly": int(args.ly),
        "n_qubits": 2 * int(args.lx) * int(args.ly),
        "n_samples_per_class_total": int(args.n_samples_per_class),
        "n_test_groups": int(args.n_test_groups),
        "noise": float(args.noise),
        "epochs": int(args.epochs),
        "seeds": seeds,
        "train_group_grid": sorted({int(p["n_train_groups"]) for p in points}),
        "valid_n_train_groups_cap": int(max_train_groups),
        "n_train_groups_dropped": dropped,
        "shots_grid": sorted({int(p["shots_per_axis_per_sample"]) for p in points}),
        "swap_shots_grid": sorted({int(p["swap_test_shots"]) for p in points}),
        "limit_points": int(args.limit_points),
        "feature_arm": str(args.feature_arm),
        "dataset": str(args.dataset),
        "iso_g": float(args.iso_g),
        "iso_label": str(args.iso_label),
        "iso_window": None if args.iso_window is None else float(args.iso_window),
        "iso_jitter": float(args.iso_jitter),
        "include_equivariant": bool(args.include_equivariant),
        "include_nonlocal": bool(args.include_nonlocal),
        "knn_k": int(args.knn_k),
        "n_clusters": int(args.n_clusters),
        "input_setting": {
            "features_for_supervised_nn": {
                "local": "finite-shot single-qubit Pauli (X,Y,Z) expectations",
                "nonlocal": "finite-shot logical-Z loop (ring product) placed in Z slots",
                "both": "local Pauli (X,Y,Z) + logical-Z loop in the Z slots",
                "xrow": "finite-shot horizontal row X-string <prod X> means in X slots of row H edges",
            }[args.feature_arm],
            "classical_baselines": (
                "classical_rbf_svm and classical_knn use the same finite-shot features, "
                "standardized on the training set (constant columns dropped); "
                "feature_ridge is the ridge reference on the same features"
            ),
            "kernel_routes": {
                "exact": "K(i,j)=|<psi_i|psi_j>|^2 from exact statevectors (statevector oracle upper bound; NOT a shot-fair comparison)",
                "swap": "shot-based swap-test estimate per pair: n0~Binomial(n_shots,(1+F)/2), F_hat=2*n0/n_shots-1 clipped to [0,1]; diagonal 1",
                "histogram": "Bhattacharyya overlap of full X/Y/Z finite-shot histograms; known degenerate at 18 qubits, kept as control only",
            },
            "swap_test_note": (
                "swap_shots = 0 means exact fidelity oracle; positive values add "
                "fidelity_kernel_svm_swap{k} and kernel_kmeans_swap{k} for the shot-based route"
            ),
            "clustering_note": (
                "k-means is transductive: fit on ALL samples (train+test) without labels; "
                "purity/ARI/NMI are computed on those same samples; no label-permutation null "
                "because clustering ignores labels; one setting n_clusters=2 (binary task)"
            ),
            "feature_arm_note": (
                "feature_arm=nonlocal/both (logical-Z loop) and xrow (row X-string) are "
                "SUPPLEMENTARY non-local diagnostics: these operators carry the label directly "
                "and are NOT a fair CNN/QCNN advantage claim"
            ),
            "dimension_map": {
                "D1_accuracy": "learners.*.accuracy (+ label_permutation_null_accuracy)",
                "D2_train_sample_efficiency": "points keyed by n_train_groups; n80.by_learner.<name>.<Gtr>.n80 (shot budget to reach target)",
                "D3_shot_budgets": "points keyed by shots_per_axis_per_sample and swap_test_shots; n80 (per-axis budget + total_train_measurements); resource_ledger",
                "D4_model_size": "learners.*.n_parameters / n_support_vectors; clustering.*.n_parameters",
                "D5_time_ledger": "learners.*.train_time_sec, clustering.*.train_time_sec, timing.*, elapsed_sec",
                "D6_significance": "seeds aggregated mean/std + label permutation null",
                "D7_equivariance": "optional --include-equivariant/--include-nonlocal",
                "D8_input_fairness": "input_setting (shared finite-shot features; xrow non-local warning)",
                "D9_ood_noise": "--noise / --iso-jitter",
                "D10_clustering_quality": "clustering.* (purity/ARI/NMI)",
                "D11_kernel_diagnostics": "cells[].kernel_diagnostics (within/between fidelity, effective rank)",
                "D12_scale": "not attempted (4x4 would be 2^32-dimensional states)",
            },
        },
        "points": points,
        "n80": _compute_n80(points, target=float(args.n80_target)),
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
    tag = f"qcnn11_compare_{args.lx}x{args.ly}_s{args.seed}_{time.strftime('%Y%m%d_%H%M%S')}"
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
    p.add_argument("--n-samples-per-class", type=int, default=16, help="total groups per class (train+test)")
    p.add_argument("--n-test-groups", type=int, default=8, help="fixed physical test groups (8 -> 16 test samples)")
    p.add_argument("--n-train-groups", default="2,4,8", help="comma list of training group counts")
    p.add_argument("--shots-grid", default="8,16,32,64", help="comma list of feature shots per sample per axis")
    p.add_argument(
        "--swap-shots-grid", default="0,64",
        help="comma list of swap-test shots per pair; 0 = exact fidelity oracle",
    )
    p.add_argument("--seeds", default="17,29,41,59", help="comma list of seeds")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--noise", type=float, default=0.0, help="toric dataset noise (D9); iso ignores it")
    p.add_argument(
        "--feature-arm", choices=("local", "nonlocal", "both", "xrow"), default="xrow",
        help="finite-shot feature arm for CNN/QCNN/ridge/classical baselines (default xrow for iso sign)",
    )
    p.add_argument("--dataset", choices=("toric", "iso"), default="iso")
    p.add_argument("--iso-g", type=float, default=0.1, help="iso |g| (sign pair g>0 vs g<0 at same |g|)")
    p.add_argument("--iso-label", choices=("sign", "magnitude"), default="sign")
    p.add_argument("--iso-window", type=float, default=None)
    p.add_argument("--iso-jitter", type=float, default=0.3, help="per-pair relative g jitter (0.3 = each pair draws g*(1+U(-0.3,0.3)))")
    p.add_argument("--include-equivariant", action="store_true", help="D7: add EquivariantQCNN")
    p.add_argument("--include-nonlocal", action="store_true", help="D7: add NonlocalQCNN")
    p.add_argument("--n80-target", type=float, default=0.8,
                   help="accuracy target for the N80 transition-budget summary (default 0.8)")
    p.add_argument("--knn-k", type=int, default=3)
    p.add_argument("--n-clusters", type=int, default=2)
    p.add_argument("--limit-points", type=int, default=0, help="debug: keep only first N grid points")
    p.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "results"))
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
