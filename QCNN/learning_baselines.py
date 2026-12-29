"""Three parallel learners for the QCNN-0 comparison pilot.

Same controlled local-information input for every CNN/QCNN learner: the
single-qubit Pauli expectation sequence (X_i, Y_i, Z_i) per qubit, standardized
on the training set only.  This matches the existing local Ridge baseline.
The supervised quantum kernel is trained on exact state vectors, which is the
only faithful quantum-kernel invocation.  Per-learner feature contract is
recorded in each result so the comparison is explicit.

Learners:
1. supervised_quantum_kernel: fidelity kernel K(i,j) = |<psi_i|psi_j>|^2 between
   exact state vectors, linear/precomputed SVM.
2. classic_cnn: small 1-D CNN over the single-qubit Pauli feature sequence.
3. qcnn_pooling: 1-D convolutional + REAL pooling (global average over qubit
   axis after all layers); halves the qubit axis per layer when even.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class FitResult:
    name: str
    scores_train: np.ndarray
    scores_test: np.ndarray
    n_parameters: int = 0
    train_time_sec: float = 0.0
    extra: dict = field(default_factory=dict)


def _standardize(x_train: np.ndarray, x_apply: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0)
    sd = np.where(sd > eps, sd, 1.0)
    return (x_apply - mu) / sd


class SupervisedQuantumKernel:
    """Fidelity-kernel SVM on exact state vectors."""

    name = "supervised_quantum_kernel"

    def fit(self, train_states: np.ndarray, y_train: np.ndarray,
            test_states: np.ndarray, **kw) -> FitResult:
        from sklearn.svm import SVC

        t0 = time.time()
        train_states = np.asarray(train_states, dtype=np.complex128)
        test_states = np.asarray(test_states, dtype=np.complex128)

        def kernel(a, b):
            return np.abs(a.conj() @ b.T) ** 2

        k_train = kernel(train_states, train_states)
        k_test = kernel(test_states, train_states)
        clf = SVC(kernel="precomputed", probability=False)
        clf.fit(k_train, y_train)
        train_scores = clf.decision_function(k_train)
        test_scores = clf.decision_function(k_test)
        return FitResult(
            name=self.name,
            scores_train=train_scores,
            scores_test=test_scores,
            n_parameters=int(k_train.size),
            train_time_sec=time.time() - t0,
            extra={
                "features": "exact state vector",
                "kernel": "fidelity |<psi_i|psi_j>|^2",
                "n_support_vectors": int(len(clf.support_)),
            },
        )

    def fit_kernel(self, k_train: np.ndarray, y_train: np.ndarray,
                   k_test: np.ndarray, **kw) -> FitResult:
        """Fit the SVM on a precomputed kernel matrix (finite-shot histograms)."""
        from sklearn.svm import SVC

        t0 = time.time()
        k_train = np.asarray(k_train, dtype=np.float64)
        k_test = np.asarray(k_test, dtype=np.float64)
        clf = SVC(kernel="precomputed", probability=False)
        clf.fit(k_train, y_train)
        train_scores = clf.decision_function(k_train)
        test_scores = clf.decision_function(k_test)
        return FitResult(
            name=self.name,
            scores_train=train_scores,
            scores_test=test_scores,
            n_parameters=int(k_train.size),
            train_time_sec=time.time() - t0,
            extra={
                "features": "finite-shot full X/Y/Z histograms",
                "kernel": "Bhattacharyya overlap mean over X,Y,Z axes",
                "n_support_vectors": int(len(clf.support_)),
            },
        )


class ClassicCNN:
    """Small 1-D CNN on single-qubit Pauli feature sequences."""

    name = "classic_cnn"

    def fit(self, x_train: np.ndarray, y_train: np.ndarray,
            x_test: np.ndarray, **kw) -> FitResult:
        import torch
        import torch.nn as nn

        torch.manual_seed(int(kw.get("seed", 0)))
        t0 = time.time()
        xa = np.asarray(x_train, np.float64)
        xb = np.asarray(x_test, np.float64)
        nq = xa.shape[1] // 3
        x_train_seq = torch.tensor(_standardize(xa, xa).reshape(-1, nq, 3), dtype=torch.float32)
        x_test_seq = torch.tensor(_standardize(xa, xb).reshape(-1, nq, 3), dtype=torch.float32)
        y_train_t = torch.tensor(np.asarray(y_train, np.float32)).reshape(-1)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv1d(3, 8, kernel_size=3, padding=1)
                self.conv2 = nn.Conv1d(8, 8, kernel_size=3, padding=1)
                self.head = nn.Linear(8, 1)

            def forward(self, x):
                h = x.transpose(1, 2)
                h = torch.relu(self.conv1(h))
                h = torch.relu(self.conv2(h))
                h = h.mean(dim=2)
                return self.head(h).squeeze(-1)

        net = Net()
        opt = torch.optim.Adam(net.parameters(), lr=0.02)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        net.train()
        for _ in range(int(kw.get("epochs", 60))):
            opt.zero_grad()
            loss = loss_fn(net(x_train_seq), y_train_t)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            train_scores = net(x_train_seq).numpy()
            test_scores = net(x_test_seq).numpy()
        return FitResult(
            name=self.name,
            scores_train=train_scores,
            scores_test=test_scores,
            n_parameters=int(sum(p.numel() for p in net.parameters())),
            train_time_sec=time.time() - t0,
            extra={
                "features": "single-qubit Pauli (X,Y,Z) sequence",
                "epochs": int(kw.get("epochs", 60)),
            },
        )


class QCNNWithPooling:
    """Convolutional QCNN variant with REAL pooling on qubit axis.

    Coupling layers are nearest-neighbor convolutions; pooling halves the qubit
    axis each layer (mean or max) and the final readout is a global average.
    Classical simulation of a QCNN-style architecture on local features.
    """

    name = "qcnn_pooling"

    def fit(self, x_train: np.ndarray, y_train: np.ndarray,
            x_test: np.ndarray, **kw) -> FitResult:
        import torch
        import torch.nn as nn

        torch.manual_seed(int(kw.get("seed", 0)))
        t0 = time.time()
        xa = np.asarray(x_train, np.float64)
        xb = np.asarray(x_test, np.float64)
        nq = xa.shape[1] // 3
        n_layers = int(kw.get("n_layers", 2))
        pool = str(kw.get("pool", "mean"))
        x_train_seq = torch.tensor(_standardize(xa, xa).reshape(-1, nq, 3), dtype=torch.float32)
        x_test_seq = torch.tensor(_standardize(xa, xb).reshape(-1, nq, 3), dtype=torch.float32)
        y_train_t = torch.tensor(np.asarray(y_train, np.float32)).reshape(-1)

        class QCNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.rot = nn.ModuleList([nn.Linear(3, 3) for _ in range(n_layers)])
                self.conv = nn.ModuleList([nn.Conv1d(3, 3, kernel_size=3, padding=1)
                                           for _ in range(n_layers)])
                self.head = nn.Linear(3, 1)

            def forward(self, x):
                h = x
                for layer in range(n_layers):
                    v = torch.tanh(self.rot[layer](h))
                    c = self.conv[layer](v.transpose(1, 2)).transpose(1, 2)
                    h = v + c
                    if h.shape[1] >= 2 and h.shape[1] % 2 == 0:
                        h2 = h.reshape(h.shape[0], h.shape[1] // 2, 2, 3)
                        h = h2.max(dim=2).values if pool == "max" else h2.mean(dim=2)
                    else:
                        h = h.mean(dim=1, keepdim=True)
                pooled = h.mean(dim=1)
                return self.head(pooled).squeeze(-1)

        net = QCNN()
        opt = torch.optim.Adam(net.parameters(), lr=0.02)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        net.train()
        for _ in range(int(kw.get("epochs", 60))):
            opt.zero_grad()
            loss = loss_fn(net(x_train_seq), y_train_t)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            train_scores = net(x_train_seq).numpy()
            test_scores = net(x_test_seq).numpy()
        return FitResult(
            name=self.name,
            scores_train=train_scores,
            scores_test=test_scores,
            n_parameters=int(sum(p.numel() for p in net.parameters())),
            train_time_sec=time.time() - t0,
            extra={
                "features": "single-qubit Pauli (X,Y,Z) sequence",
                "n_layers": n_layers,
                "pool": pool,
                "reduction": "nq -> nq/2 per layer, global mean readout",
                "epochs": int(kw.get("epochs", 60)),
            },
        )
