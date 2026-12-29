"""QCNN-3 comparison: same data, same group split, same ledger, three learners.

Learners: supervised fidelity quantum kernel, classic 1-D CNN, QCNN with real
pooling.  All see the SAME controlled local information setting and the same
train/test physical-group split.  The local Pauli Ridge baseline and a
label-permutation null are reported as reference points.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from toric_sector import (
    build_dataset,
    histogram_kernel_matrix,
    local_pauli_features,
    sample_pauli_shots,
)
from pilot_run import _accuracy, _ridge_scores, _split_groups
from learning_baselines import ClassicCNN, QCNNWithPooling, SupervisedQuantumKernel


def _permute_labels(y_train: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = y_train.copy()
    rng.shuffle(y)
    return y


def run(args: argparse.Namespace) -> int:
    t0 = time.time()
    data = build_dataset(
        lx=args.lx,
        ly=args.ly,
        n_samples_per_class=args.n_samples_per_class,
        seed=args.seed,
        noise=args.noise,
    )
    nq = data.n_qubits
    train, test = _split_groups(data.group_ids, args.n_test_groups)

    # Unified finite-shot input: one rotated-state X/Y/Z measurement process for
    # every sample.  CNN/QCNN consume the single-qubit expectation features;
    # the quantum kernel consumes the Bhattacharyya overlap of the FULL shot
    # histograms from the same shots.  No learner sees the exact state vector.
    if args.shots > 0:
        features, counts = sample_pauli_shots(data.states, nq, args.shots, args.seed + 7)
        kernel_matrix = histogram_kernel_matrix(counts, args.shots)
        input_source = f"finite-shot rotated measurements, {args.shots} shots/axis/sample"
    else:
        features = local_pauli_features(data.states, nq)
        counts = None
        kernel_matrix = None
        input_source = "exact single-qubit Pauli expectations (no finite shots)"
    x_tr, x_te = data.states[train], data.states[test]
    f_tr, f_te = features[train], features[test]
    y_all = data.labels.astype(np.float64)
    y_tr, y_te = y_all[train], y_all[test]

    # Local Pauli Ridge reference
    ridge_scores_te = _ridge_scores(f_tr, y_tr, f_te)
    ridge_acc = _accuracy(y_te, ridge_scores_te)
    y_perm = _permute_labels(y_tr, args.seed + 17)
    ridge_null_acc = _accuracy(y_te, _ridge_scores(f_tr, y_perm, f_te))

    learners = {
        "classic_cnn": ClassicCNN(),
        "qcnn_pooling": QCNNWithPooling(),
        "supervised_quantum_kernel": SupervisedQuantumKernel(),
    }

    results = {}
    for name, learner in learners.items():
        if name == "supervised_quantum_kernel":
            if kernel_matrix is not None:
                r = learner.fit_kernel(kernel_matrix[np.ix_(train, train)], y_tr,
                                       kernel_matrix[np.ix_(test, train)])
                r_null = learner.fit_kernel(kernel_matrix[np.ix_(train, train)], y_perm,
                                            kernel_matrix[np.ix_(test, train)])
            else:
                r = learner.fit(x_tr, y_tr, x_te)
                r_null = learner.fit(x_tr, y_perm, x_te)
        else:
            r = learner.fit(f_tr, y_tr, f_te, seed=args.seed, epochs=args.epochs)
            r_null = learner.fit(f_tr, y_perm, f_te, seed=args.seed + 17, epochs=args.epochs)
        acc = _accuracy(y_te, r.scores_test)
        null_acc = _accuracy(y_te, r_null.scores_test)
        results[name] = {
            "accuracy": float(acc),
            "label_permutation_null_accuracy": float(null_acc),
            "n_parameters": int(r.n_parameters),
            "train_time_sec": float(r.train_time_sec),
            "extra": r.extra,
        }

    summary = {
        "status": "ok",
        "task": "toric_sector_logical_sector",
        "note": "same data and split for all learners; tiny smoke (not a model conclusion)",
        "n_qubits": int(nq),
        "lx": int(args.lx),
        "ly": int(args.ly),
        "n_samples": int(data.states.shape[0]),
        "n_train": int(train.size),
        "n_test": int(test.size),
        "n_physical_groups": int(len(np.unique(data.group_ids))),
        "model": "toric_sector",
        "easy_control_baseline": {
            "local_pauli_ridge_accuracy": float(ridge_acc),
            "local_pauli_ridge_permutation_null_accuracy": float(ridge_null_acc),
        },
        "learners": results,
        "input_setting": {
            "features_for_cnn_qcnn": "finite-shot single-qubit Pauli (X,Y,Z) expectations per qubit",
            "features_for_kernel": "Bhattacharyya overlap of full X/Y/Z finite-shot histograms",
            "input_source": input_source,
            "shots_per_axis_per_sample": int(args.shots),
            "measurement_axes": ["X", "Y", "Z"],
            "comparison_note": (
                "all learners see the same finite-shot dataset; no exact state vector is "
                "given to any learner; kernel uses global histograms as measuring global "
                "strings, CNN/QCNN use single-qubit marginals"
            ),
        },
        "seed": int(args.seed),
        "epochs": int(args.epochs) if "epochs" in vars(args) else 0,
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
    tag = f"qcnn3_compare_{args.lx}x{args.ly}_s{args.seed}_{time.strftime('%Y%m%d_%H%M%S')}"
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
    p.add_argument("--n-samples-per-class", type=int, default=6)
    p.add_argument("--n-test-groups", type=int, default=2)
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--shots", type=int, default=4096, help="shots per sample per axis for finite-shot input")
    p.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "results"))
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run(build_argparser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
