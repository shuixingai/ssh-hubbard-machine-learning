"""Minimal QCNN-0 pilot runner: inspect local information before ML models."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

try:
    from toric_sector import (
        build_dataset,
        local_pauli_features,
        local_rdm1,
        local_rdm2,
        local_rdm_subset,
        rdm_from_counts,
        rdm_match_by_site_pair,
        rdm_match_score,
        region_sites,
        sample_computational_shots,
    )
except ImportError:  # package import
    from .toric_sector import (
        build_dataset,
        local_pauli_features,
        local_rdm1,
        local_rdm2,
        local_rdm_subset,
        rdm_from_counts,
        rdm_match_by_site_pair,
        rdm_match_score,
        region_sites,
        sample_computational_shots,
    )


def _split_groups(group_ids: np.ndarray, n_test: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic group split; all samples from one physical group stay together."""
    groups = np.unique(group_ids)
    if len(groups) < 2:
        raise ValueError("at least two physical groups are required")
    n_test = max(1, min(int(n_test), len(groups) - 1))
    test_groups = set(int(g) for g in groups[-n_test:])
    test = np.array([int(g) in test_groups for g in group_ids], dtype=bool)
    return np.where(~test)[0], np.where(test)[0]


def _ridge_scores(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, lam: float = 1e-3) -> np.ndarray:
    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    tr = (x_train - mu) / sd
    te = (x_test - mu) / sd
    clf = tr.mean(axis=0)
    centered = tr - clf
    w = np.linalg.solve(centered.T @ centered + lam * np.eye(tr.shape[1]), centered.T @ (y_train - y_train.mean()))
    return te @ w + y_train.mean()


def _accuracy(y_true: np.ndarray, scores: np.ndarray) -> float:
    pred = (scores >= 0.5).astype(np.int8)
    return float(np.mean(pred == y_true))


def run(args: argparse.Namespace) -> int:
    t0 = time.time()
    config = {"lx": args.lx, "ly": args.ly}
    data = build_dataset(
        lx=args.lx,
        ly=args.ly,
        n_samples_per_class=args.n_samples_per_class,
        seed=args.seed,
        noise=args.noise,
    )
    features = local_pauli_features(data.states, data.n_qubits)
    train, test = _split_groups(data.group_ids, args.n_test_groups)
    y = data.labels.astype(np.float64)
    scores = _ridge_scores(features[train], y[train], features[test])
    acc = _accuracy(y[test], scores)

    # Leakage null: permute labels only inside the training set, never touch test labels.
    rng = np.random.default_rng(args.seed + 17)
    y_perm = y[train].copy()
    rng.shuffle(y_perm)
    null_scores = _ridge_scores(features[train], y_perm, features[test])
    null_acc = _accuracy(y[test], null_scores)

    parent_idx = np.array([2 * k for k in range(args.n_samples_per_class)], dtype=int)

    # One-site RDM matching (existing checkpoint).
    rdms1 = [local_rdm1(s, data.n_qubits) for s in data.states]
    local_dist = np.array(
        [rdm_match_score(rdms1[i], rdms1[i + 1]) for i in parent_idx], dtype=float
    )

    # Two-site RDM matching: every unordered qubit pair, both sectors.
    n_qubits = data.n_qubits
    rdm2_all = [local_rdm2(s, n_qubits) for s in data.states]
    pair_keys = sorted(rdm2_all[0])
    pair_dist_rows = [rdm_match_by_site_pair(rdm2_all[i], rdm2_all[i + 1]) for i in parent_idx]
    pair_dist = np.asarray(pair_dist_rows, dtype=float)
    worst_pair = pair_keys[int(np.argmax(pair_dist.max(axis=0)))]
    local_rdm2_summary = {
        "n_site_pairs": len(pair_keys),
        "n_rdm_entries": int(pair_dist.size),
        "frobenius_mean": float(pair_dist.mean()),
        "frobenius_max": float(pair_dist.max()),
        "worst_pair": [int(worst_pair[0]), int(worst_pair[1])],
        "per_pair_frobenius_mean": {
            f"{i},{j}": float(pair_dist[:, idx].mean()) for idx, (i, j) in enumerate(pair_keys)
        },
        "per_pair_frobenius_max": {
            f"{i},{j}": float(pair_dist[:, idx].max()) for idx, (i, j) in enumerate(pair_keys)
        },
    }

    # Contiguous sub-region matching: width x height blocks on the torus.
    region_w = int(args.region_width) if args.region_width else max(1, data.lx - 1)
    region_h = int(args.region_height) if args.region_height else max(1, data.ly - 1)
    region_d = int(args.region_dims) if args.region_dims else 3
    region_d = max(1, min(region_d, 6))
    regions = region_sites(data.lx, data.ly, region_w, region_h)
    region_all = [local_rdm_subset(s, n_qubits, regions) for s in data.states]
    region_dist = np.array(
        [rdm_match_score(region_all[i], region_all[i + 1]) for i in parent_idx], dtype=float
    )

    # Reduced density matrix spectra for regions of increasing size (bipartite block size).
    block_sizes = sorted({1, 2, 3, max(1, region_w * region_h * 2)})
    block_summary = []
    for block_sites in block_sizes:
        sites = regions[:block_sites] if block_sites <= len(regions) else regions
        rdm = [local_rdm_subset(s, n_qubits, sites) for s in data.states]
        d = [rdm_match_score(rdm[i], rdm[i + 1]) for i in parent_idx]
        purity = [float(np.real(np.trace(r @ r)).real) for r in rdm]
        block_summary.append({
            "sites": len(sites),
            "n_qubits_in_region": len(sites),
            "rdm_rank_max": int(max(len(np.linalg.eigvalsh(r + r.T.conj()).real) for r in rdm)),
            "frobenius_mean": float(np.mean(d)),
            "frobenius_max": float(np.max(d)),
            "purity_mean": float(np.mean(purity)),
        })

    # Region expansion: contiguous vertex blocks of increasing area on the torus,
    # reporting both exact-region matching across the whole family.
    expansion_areas = sorted({(1, 1), (1, 2), (2, 1), (max(1, data.lx - 1), max(1, data.ly - 1)), (data.lx, data.ly)})
    expansion_summary = []
    for (w, h) in expansion_areas:
        if w > data.lx or h > data.ly:
            continue
        sites = region_sites(data.lx, data.ly, w, h)
        if len(sites) > 10:
            continue  # keep exact RDM tractable; larger regions via finite-shot block
        rdm = [local_rdm_subset(s, n_qubits, sites) for s in data.states]
        d = [rdm_match_score(rdm[i], rdm[i + 1]) for i in parent_idx]
        expansion_summary.append({
            "region_width": w,
            "region_height": h,
            "n_qubits_in_region": len(sites),
            "frobenius_mean": float(np.mean(d)),
            "frobenius_max": float(np.max(d)),
        })

    # Finite-shot computational-basis diagnostics (statistical matching, not quantum
    # advantage): exact vs empirical RDM on the chosen region for several shot counts.
    finite_shot_summary = []
    if args.shots > 0:
        region_rdm_exact = region_all
        # Analytical finite-shot spread of marginal probabilities: ||e_p|| = sqrt(1 - sum p^2).
        # Exact local RDMs are identical across labels, so this spread is a sampling floor,
        # not a physical difference.
        region_p0 = np.diag(region_rdm_exact[0]).real
        psum2 = float(np.sum(region_p0 ** 2))
        for shot_count in (args.shots, args.shots * 4):
            shots_seed = args.seed + 100000 + shot_count
            bits, _ = sample_computational_shots(data.states, n_qubits, shot_count, shots_seed)
            emp = [rdm_from_counts(bits[i], n_qubits, regions) for i in range(bits.shape[0])]
            d_emp = [rdm_match_score(emp[i], emp[i + 1]) for i in parent_idx]
            d_exact = [
                rdm_match_score(
                    rdm_from_counts(bits[i], n_qubits, regions),
                    np.diag(np.diag(region_rdm_exact[i]).real),
                )
                for i in range(bits.shape[0])
            ]
            paired_se_mean = float(np.std(d_emp, ddof=1)) if len(d_emp) > 1 else 0.0
            finite_shot_summary.append({
                "n_shots": shot_count,
                "seed": shots_seed,
                "empirical_vs_exact_frobenius_mean": float(np.mean(d_exact)),
                "empirical_vs_exact_frobenius_max": float(np.max(d_exact)),
                "site_marginal_match_frobenius_mean": float(np.mean(d_emp)),
                "site_marginal_match_frobenius_max": float(np.max(d_emp)),
                "site_marginal_pair_std": paired_se_mean,
                "expected_single_sample_spread": float(np.sqrt(max(0.0, (1.0 - psum2) / shot_count))),
                "shot_floor_fraction": float(np.mean(d_emp) / max(1e-12, float(np.sqrt((1.0 - psum2) / shot_count)))),
                "trace": float(np.trace(emp[0]).real),
                "estimate_kind": "computational-basis marginal (diagonal only; coherences not estimated)",
            })

    # A deterministic normalized state check is a diagnostic, not a physics model.
    norms = np.linalg.norm(data.states, axis=1)
    summary = {
        "status": "ok",
        "model": "toric_sector",
        "note": "explicit logical-sector calibration states; not an equilibrium TC phase-transition result",
        "n_qubits": data.n_qubits,
        "lx": data.lx,
        "ly": data.ly,
        "n_samples": int(data.states.shape[0]),
        "n_train": int(train.size),
        "n_test": int(test.size),
        "n_physical_groups": int(len(np.unique(data.group_ids))),
        "local_feature_dim": int(features.shape[1]),
        "local_baseline_accuracy": acc,
        "label_permutation_null_accuracy": null_acc,
        "local_rdm_pair_frobenius_mean": float(np.mean(local_dist)),
        "local_rdm_pair_frobenius_max": float(np.max(local_dist)),
        "local_rdm2": local_rdm2_summary,
        "subregion_rdm": {
            "region_width": region_w,
            "region_height": region_h,
            "sites": [int(s) for s in regions],
            "n_qubits_in_region": len(regions),
            "rdm_dim": 1 << len(regions),
            "frobenius_mean": float(np.mean(region_dist)),
            "frobenius_max": float(np.max(region_dist)),
            "block_summary": block_summary,
        },
        "region_expansion": expansion_summary,
        "finite_shots": finite_shot_summary,
        "norm_max_abs_error": float(np.max(np.abs(norms - 1.0))),
        "stabilizer_residual": float(data.stabilizer_residual),
        "logical_z_residual": float(data.logical_z_residual),
        "base_orthogonality": float(data.base_orthogonality),
        "seed": args.seed,
        "noise": args.noise,
        "elapsed_sec": round(time.time() - t0, 4),
        "git_root": "data_creation",
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
    }

    outdir = Path(args.output_dir).expanduser()
    if not outdir.is_absolute():
        outdir = Path(__file__).resolve().parent / outdir
    outdir = outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    tag = f"qcnn0_{args.lx}x{args.ly}_s{args.seed}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_json = outdir / f"{tag}.json"
    summary_path = outdir / f"{tag}_summary.json"
    for path in (out_json, summary_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing result: {path}")
    summary_changed = dict(summary)
    summary_changed["output_json"] = str(out_json)
    summary_changed["config"] = config
    out_json.write_text(json.dumps(summary_changed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary_changed, ensure_ascii=False, indent=2))
    return 0


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lx", type=int, default=3)
    p.add_argument("--ly", type=int, default=3)
    p.add_argument("--n-samples-per-class", type=int, default=8)
    p.add_argument("--n-test-groups", type=int, default=2)
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--region-width", type=int, default=0, help="contiguous region width in vertices (0 = lx-1)")
    p.add_argument("--region-height", type=int, default=0, help="contiguous region height in vertices (0 = ly-1)")
    p.add_argument("--region-dims", type=int, default=0, help="reserved; 0 = use region sites directly")
    p.add_argument("--shots", type=int, default=0, help="computational-basis shots per sample for finite-shot diagnostics (0 = skip)")
    p.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "results"))
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run(build_argparser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
