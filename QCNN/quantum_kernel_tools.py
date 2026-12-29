"""Post-QCNN-10 tools: fidelity / swap-test kernels and clustering.

Dimensions covered (see QCNN10_sign_xrow_收尾对照.md "下一阶段对比维度清单"):
  D10 unsupervised clustering quality: kernel k-means, classical k-means and
      label-based clustering metrics (purity / ARI / NMI).
  D11 structure diagnostics: kernel spectrum / effective rank / within-between overlap.
  D3  shot budget of a quantum kernel: ``swap_test_fidelity_matrix`` models
      n_shots single-shot swap-test outcomes per pair instead of the exact overlap.

Three kernel routes (kept explicitly separate):
  exact     : K(i,j) = |<psi_i|psi_j>|^2 from exact statevectors (oracle upper bound)
  swap      : shot-based swap-test estimate of the same overlap.  A swap test on
              |psi_i>|psi_j> returns outcome 0 with P0 = (1 + F) / 2; over n_shots
              independent copies F_hat = 2*n0/n_shots - 1 is unbiased with
              Var(F_hat) = (1 - F^2) / n_shots.  Estimates are clipped to [0, 1]
              (physical overlap range); the diagonal is kept at 1.
  histogram : full-basis X/Y/Z shot-histogram Bhattacharyya overlap, provided in
              toric_sector.histogram_kernel_matrix; known to be information-less
              at 18 qubits and used only as a degenerate control in the runner.
"""

from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np


# --------------------------------------------------------------------------- #
# Kernels
# --------------------------------------------------------------------------- #

def fidelity_kernel_matrix(states: np.ndarray) -> np.ndarray:
    """Exact fidelity kernel K(i,j) = |<psi_i|psi_j>|^2 from statevectors (oracle)."""
    s = np.asarray(states, dtype=np.complex128)
    if s.ndim == 1:
        s = s[None, :]
    if s.ndim != 2:
        raise ValueError("states must have shape (n_samples, dim)")
    k = np.abs(s.conj() @ s.T) ** 2
    k = 0.5 * (k + k.T)
    np.fill_diagonal(k, 1.0)
    return np.asarray(k, dtype=np.float64)


def swap_test_fidelity_matrix(k_exact: np.ndarray, n_shots: int, seed: int) -> np.ndarray:
    """Shot-based swap-test estimate of the fidelity matrix.

    For every unordered pair (i, j), i != j, draw n0 ~ Binomial(n_shots, (1 + F_ij)/2)
    with F_ij the exact overlap, set F_hat = 2*n0/n_shots - 1 and clip to [0, 1].
    The diagonal is 1 (a swap test of a state with itself always yields +1).
    This models the *measurement* cost of a swap test; state preparation is not
    counted here (the runner tracks the pair/shot ledger separately).
    """
    if int(n_shots) < 1:
        raise ValueError("n_shots must be >= 1")
    k = np.asarray(k_exact, dtype=np.float64)
    if k.ndim != 2 or k.shape[0] != k.shape[1]:
        raise ValueError("k_exact must be a square matrix")
    n = k.shape[0]
    n_shots = int(n_shots)
    rng = np.random.default_rng(seed)
    f = np.clip(0.5 * (k + k.T), 0.0, 1.0)
    out = np.ones((n, n), dtype=np.float64)
    iu = np.triu_indices(n, k=1)
    if iu[0].size:
        p0 = 0.5 * (1.0 + f[iu])
        n0 = rng.binomial(n_shots, p0)
        est = np.clip(2.0 * n0 / n_shots - 1.0, 0.0, 1.0)
        out[iu] = est
        out[(iu[1], iu[0])] = est
    return out


def kernel_diagnostics(k: np.ndarray, labels: Optional[np.ndarray] = None) -> Dict[str, object]:
    """Spectrum / effective rank / class-overlap summary of a kernel matrix (D11)."""
    k = np.asarray(k, dtype=np.float64)
    if k.ndim != 2 or k.shape[0] != k.shape[1]:
        raise ValueError("kernel must be a square matrix")
    n = k.shape[0]
    ks = 0.5 * (k + k.T)
    w = np.linalg.eigvalsh(ks)
    tr = float(np.trace(ks))
    fro2 = float(np.sum(ks * ks))
    off = ~np.eye(n, dtype=bool)
    out: Dict[str, object] = {
        "n": int(n),
        "trace": tr,
        "offdiag_mean": float(ks[off].mean()) if n > 1 else 0.0,
        "lambda_max": float(w[-1]),
        "lambda_min": float(w[0]),
        "negative_eigenvalue_count": int(np.sum(w < -1e-9)),
        "effective_rank": float((tr * tr) / fro2) if fro2 > 0.0 else 0.0,
        "condition_number": (
            float(w[-1] / w[0]) if w[0] > 1e-12 else None
        ),
    }
    if labels is not None:
        y = np.asarray(labels).ravel()
        if y.size != n:
            raise ValueError("labels length must match kernel size")
        same = (y[:, None] == y[None, :]) & off
        diff = y[:, None] != y[None, :]
        out["within_mean"] = float(ks[same].mean()) if np.any(same) else 0.0
        out["between_mean"] = float(ks[diff].mean()) if np.any(diff) else 0.0
    return out


# --------------------------------------------------------------------------- #
# Supervised kernel SVM
# --------------------------------------------------------------------------- #

def fit_kernel_svm(
    k_train: np.ndarray,
    y_train: np.ndarray,
    k_test: np.ndarray,
) -> Dict[str, object]:
    """Fit a precomputed-kernel SVM; scores are signed decision values (>0 => class 1).

    NOTE: the historical efficiency_run ``_accuracy`` uses a 0.5 threshold which is
    only valid for probabilities/regression scores; callers of this function must
    evaluate ``(scores > 0) == y_true`` (see ``signed_accuracy``).
    """
    from sklearn.svm import SVC

    t0 = time.time()
    k_train = np.asarray(k_train, dtype=np.float64)
    k_test = np.asarray(k_test, dtype=np.float64)
    clf = SVC(kernel="precomputed", probability=False)
    clf.fit(k_train, y_train)
    scores_test = np.asarray(clf.decision_function(k_test), dtype=np.float64).reshape(-1)
    scores_train = np.asarray(clf.decision_function(k_train), dtype=np.float64).reshape(-1)
    return {
        "scores_test": scores_test,
        "scores_train": scores_train,
        "n_support_vectors": int(len(clf.support_)),
        "n_parameters": int(k_train.size),
        "train_time_sec": float(time.time() - t0),
    }


def signed_accuracy(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Accuracy for signed decision-function scores (class 1 iff score > 0)."""
    pred = (np.asarray(scores) > 0.0).astype(np.float64)
    return float(np.mean(pred == np.asarray(y_true, dtype=np.float64)))


# --------------------------------------------------------------------------- #
# Standardization helper (shared with the runner)
# --------------------------------------------------------------------------- #

def standardize_nonconstant(x: np.ndarray) -> np.ndarray:
    """Column-standardize only non-constant columns; constant columns become 0."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("expected a 2-D array")
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    mask = sd > 1e-12
    out = np.zeros_like(x)
    if np.any(mask):
        out[:, mask] = (x[:, mask] - mu[mask]) / sd[mask]
    return out


# --------------------------------------------------------------------------- #
# Clustering
# --------------------------------------------------------------------------- #

def classical_kmeans(
    features: np.ndarray,
    n_clusters: int = 2,
    *,
    seed: int = 0,
    n_init: int = 10,
) -> Dict[str, object]:
    """Classical k-means on standardized features (D10 classical control)."""
    from sklearn.cluster import KMeans

    t0 = time.time()
    x = standardize_nonconstant(features)
    n_clusters = int(n_clusters)
    km = KMeans(n_clusters=n_clusters, random_state=int(seed), n_init=int(n_init))
    labels = km.fit_predict(x)
    return {
        "labels": labels.astype(int),
        "inertia": float(km.inertia_),
        "n_iter": int(km.n_iter_),
        "n_clusters": n_clusters,
        "n_parameters": int(n_clusters * x.shape[1]),
        "train_time_sec": float(time.time() - t0),
    }


def kernel_kmeans(
    k: np.ndarray,
    n_clusters: int = 2,
    *,
    seed: int = 0,
    n_init: int = 10,
    max_iter: int = 100,
) -> Dict[str, object]:
    """Kernel k-means (kernel-space Lloyd iterations) on a precomputed kernel.

    Objective: sum_c sum_{i in C_c} ||phi_i - mu_c||^2 with mu_c the feature-space
    mean of cluster c:
        d(i, c) = K_ii - 2/|C_c| sum_{j in C_c} K_ij
                  + 1/|C_c|^2 sum_{j,l in C_c} K_jl
    Objective = trace(K) - sum_c (1/|C_c|) 1_c^T K 1_c.
    Random-assignment initialization repeated n_init times; best objective kept.
    """
    k = np.asarray(k, dtype=np.float64)
    if k.ndim != 2 or k.shape[0] != k.shape[1]:
        raise ValueError("k must be a square matrix")
    n = k.shape[0]
    n_clusters = int(n_clusters)
    if n_clusters < 1 or n_clusters > n:
        raise ValueError("n_clusters must be in [1, n]")
    if int(n_init) < 1 or int(max_iter) < 1:
        raise ValueError("n_init and max_iter must be >= 1")
    t0 = time.time()
    k = 0.5 * (k + k.T)
    diag = np.diag(k).copy()
    if n_clusters == 1:
        return {
            "labels": np.zeros(n, dtype=int),
            "objective": float(diag.sum() - k.sum() / n),
            "n_iter": 0,
            "n_clusters": 1,
            "n_parameters": int(n),
            "train_time_sec": float(time.time() - t0),
        }
    rng = np.random.default_rng(int(seed))
    best_labels: Optional[np.ndarray] = None
    best_objective = float("inf")
    best_iter = 0
    for _ in range(int(n_init)):
        labels = rng.integers(0, n_clusters, size=n)
        counts = np.bincount(labels, minlength=n_clusters)
        # make sure every cluster starts non-empty
        for c in range(n_clusters):
            while counts[c] == 0:
                donors = np.where(counts > 1)[0]
                if donors.size == 0:
                    break
                d = int(rng.choice(donors))
                j = int(rng.choice(np.where(labels == d)[0]))
                labels[j] = c
                counts[d] -= 1
                counts[c] += 1
        n_iter_total = 0
        for _it in range(int(max_iter)):
            cross = np.empty((n, n_clusters), dtype=np.float64)
            within = np.empty(n_clusters, dtype=np.float64)
            for c in range(n_clusters):
                idx_c = np.where(labels == c)[0]
                cross[:, c] = k[:, idx_c].mean(axis=1)
                within[c] = k[np.ix_(idx_c, idx_c)].mean()
            dist = diag[:, None] - 2.0 * cross + within[None, :]
            new_labels = np.argmin(dist, axis=1)
            new_counts = np.bincount(new_labels, minlength=n_clusters)
            if np.any(new_counts == 0):
                own_dist = dist[np.arange(n), new_labels]
                order = np.argsort(-own_dist)
                for c in np.where(new_counts == 0)[0]:
                    for j in order:
                        j = int(j)
                        if new_counts[new_labels[j]] > 1:
                            new_counts[new_labels[j]] -= 1
                            new_labels[j] = c
                            new_counts[c] += 1
                            break
            n_iter_total += 1
            done = np.array_equal(new_labels, labels)
            labels = new_labels
            if done:
                break
        quad = 0.0
        for c in range(n_clusters):
            idx_c = np.where(labels == c)[0]
            if idx_c.size:
                quad += float(k[np.ix_(idx_c, idx_c)].sum()) / float(idx_c.size)
        objective = float(diag.sum() - quad)
        if objective < best_objective:
            best_objective = objective
            best_labels = labels.copy()
            best_iter = n_iter_total
    assert best_labels is not None
    return {
        "labels": best_labels.astype(int),
        "objective": float(best_objective),
        "n_iter": int(best_iter),
        "n_clusters": n_clusters,
        "n_parameters": int(n_clusters * n),
        "train_time_sec": float(time.time() - t0),
    }


def clustering_metrics(y_true: np.ndarray, labels_pred: np.ndarray) -> Dict[str, float]:
    """Label-based clustering quality: Hungarian purity, ARI and NMI."""
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    y = np.asarray(y_true).astype(int).ravel()
    p = np.asarray(labels_pred).astype(int).ravel()
    if y.shape != p.shape or y.size == 0:
        raise ValueError("y_true and labels_pred must have the same non-empty length")
    classes = np.unique(y)
    clusters = np.unique(p)
    cm = np.zeros((classes.size, clusters.size), dtype=np.int64)
    for a, c in enumerate(classes):
        for b, d in enumerate(clusters):
            cm[a, b] = int(np.sum((y == c) & (p == d)))
    r, c = linear_sum_assignment(-cm)
    purity = float(cm[r, c].sum()) / float(y.size)
    return {
        "purity": purity,
        "ari": float(adjusted_rand_score(y, p)),
        "nmi": float(normalized_mutual_info_score(y, p)),
    }


# --------------------------------------------------------------------------- #
# Self-test (reproducible, no external data)
# --------------------------------------------------------------------------- #

def _self_test() -> None:
    rng = np.random.default_rng(0)
    # two almost-orthogonal states + one noisy copy each
    def norm(v):
        return v / np.linalg.norm(v)

    e0, e1 = np.zeros(8, dtype=complex), np.zeros(8, dtype=complex)
    e0[0] = 1.0
    e1[1] = 1.0
    states = np.stack([
        norm(e0 + 0.05 * (rng.standard_normal(8) + 1j * rng.standard_normal(8))),
        norm(e1 + 0.05 * (rng.standard_normal(8) + 1j * rng.standard_normal(8))),
        norm(e0 + 0.05 * (rng.standard_normal(8) + 1j * rng.standard_normal(8))),
        norm(e1 + 0.05 * (rng.standard_normal(8) + 1j * rng.standard_normal(8))),
    ])
    y = np.array([0, 1, 0, 1])
    k = fidelity_kernel_matrix(states)
    assert k.shape == (4, 4)
    assert np.allclose(np.diag(k), 1.0)
    assert np.allclose(k, k.T)
    assert k[0, 2] > 0.90 and k[1, 3] > 0.90 and k[0, 1] < 0.1

    k_swap = swap_test_fidelity_matrix(k, 20000, seed=1)
    assert np.allclose(k_swap, k_swap.T) and np.allclose(np.diag(k_swap), 1.0)
    assert np.max(np.abs(k_swap - k)) < 0.05
    k_small = swap_test_fidelity_matrix(k, 16, seed=2)
    assert np.all((k_small >= 0.0) & (k_small <= 1.0))

    km = kernel_kmeans(k, n_clusters=2, seed=3, n_init=10)
    m = clustering_metrics(y, km["labels"])
    assert m["purity"] == 1.0 and abs(m["ari"] - 1.0) < 1e-12

    x = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.2, 5.1]])
    ckm = classical_kmeans(x, n_clusters=2, seed=0)
    assert clustering_metrics(np.array([0, 0, 1, 1]), ckm["labels"])["purity"] == 1.0

    diag = kernel_diagnostics(k, y)
    assert diag["within_mean"] > diag["between_mean"]
    assert abs(diag["effective_rank"] - 2.0) < 0.2

    # signed accuracy: positive score -> class 1
    assert signed_accuracy(np.array([0.0, 1.0]), np.array([-0.2, 0.3])) == 1.0

    # standardize: constant column -> zeros everywhere
    z = standardize_nonconstant(np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]]))
    assert np.allclose(z[:, 1], 0.0)
    print("quantum_kernel_tools self-test OK")


if __name__ == "__main__":
    _self_test()
