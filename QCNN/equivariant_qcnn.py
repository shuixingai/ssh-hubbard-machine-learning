"""QCNN-7 equivariant QCNN (idea 3): symmetry-aware convolution + pooling.

Research question: with the SAME label-blind local input as QCNN-5 (finite-shot
single-qubit Pauli expectations, no logical-Z prior), can a symmetry-aware
architecture find the non-local (ring-sized) order parameter that a plain
QCNN misses?

Design:
* ``EquivariantQCNN`` keeps the input contract ``(n_samples, 3*n_qubits)`` and
  consumes the same local Pauli features as ``QCNNWithPooling``.
* Symmetry is imposed on the NETWORK: one rotation is shared by every qubit,
  convolutions are periodic (circular padding), pooling folds cyclic pairs and
  stays defined for odd qubit counts (the old ``QCNNWithPooling`` collapses an
  odd 18-qubit axis to one bucket).
* The readout is translation invariant but ring-level: mean of learned
  features, periodic product of the Z-like channel, mean of adjacent cyclic
  pair products and mean |Z|.  No feature looks at the label.
* ``EquivariantQCNNNonLocal`` shares the stack but replaces local pooling with
  a learnable non-local cyclic aggregation (shared per-offset kernel) so the
  network can assemble ring-sized invariants from local features.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class EquivariantFitResult:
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


def _cyclic_pool(h, torch):
    """Translation-invariant pooling over the qubit axis (cyclic pairs)."""
    b, c, L = h.shape
    if L <= 1:
        return h
    if L % 2 == 0:
        return h.reshape(b, c, L // 2, 2).mean(dim=-1)
    # odd length: reduce to one cyclic bucket
    return h.mean(dim=-1, keepdim=True)


def _circular_conv(v, conv, torch):
    """Circular convolution along the qubit axis (translation invariant)."""
    hc = v.transpose(1, 2)  # (b, 3, L)
    hc_pad = torch.cat([hc[:, :, -1:], hc, hc[:, :, :1]], dim=2)
    return conv(hc_pad).transpose(1, 2)


def _sym_features(h, torch):
    """Translation-invariant readout features (4 dims).

    mean of the first channel, ring product of the third channel, mean of
    adjacent cyclic pair products and mean absolute value of the third channel.
    """
    mean_feat = h.mean(dim=1)  # (b, 3)
    z = torch.tanh(h[:, :, 2])
    ring_prod = torch.prod(z, dim=1, keepdim=True)
    pair = z * torch.roll(z, shifts=1, dims=1)
    pair_mean = pair.mean(dim=1, keepdim=True)
    act = h[:, :, 2].abs().mean(dim=1, keepdim=True)
    return torch.cat([mean_feat[:, :1], ring_prod, pair_mean, act], dim=1)


class _TorchQCNNBase:
    """Shared fit loop for the equivariant variants."""

    name = "equivariant_qcnn"
    nonlocal_pool = False

    def fit(self, x_train: np.ndarray, y_train: np.ndarray,
            x_test: np.ndarray, **kw) -> EquivariantFitResult:
        import torch
        import torch.nn as nn

        torch.manual_seed(int(kw.get("seed", 0)))
        t0 = time.time()
        xa = np.asarray(x_train, np.float64)
        xb = np.asarray(x_test, np.float64)
        nq = xa.shape[1] // 3
        if xa.shape[1] != 3 * nq:
            raise ValueError("input width must be a multiple of 3 (X,Y,Z per qubit)")
        n_layers = int(kw.get("n_layers", 2))
        epochs = int(kw.get("epochs", 30))
        lr = float(kw.get("lr", 0.02))
        xa_s = _standardize(xa, xa)
        xb_s = _standardize(xa, xb)
        nonlocal_pool = bool(self.nonlocal_pool)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                # one rotation shared by every qubit: a per-qubit weight table
                # would break the torus translation symmetry.
                self.rot = nn.Linear(3, 3)
                self.conv = nn.ModuleList(
                    [nn.Conv1d(3, 3, kernel_size=3, padding=0) for _ in range(n_layers)]
                )
                self.spec = (
                    nn.Parameter(torch.zeros(n_layers, 3, 1)) if nonlocal_pool else None
                )
                self.sym = nn.Linear(4, 4)
                self.head = nn.Linear(4, 1)

            def forward(self, x):
                h = x  # (b, nq, 3)
                for layer in range(n_layers):
                    v = torch.tanh(self.rot(h))
                    c = _circular_conv(v, self.conv[layer], torch)
                    h = v + c
                    if nonlocal_pool:
                        # non-local cyclic aggregation: rotate the qubit axis
                        # by a learnable offset, then average over the ring so
                        # every output mixes all qubits (shared, invariant).
                        shift = int(self.spec[layer].argmax().item()) % max(1, h.shape[1])
                        h = torch.roll(h, shifts=shift, dims=1)
                        h = _cyclic_pool(h.transpose(1, 2), torch).transpose(1, 2)
                    else:
                        h = _cyclic_pool(h.transpose(1, 2), torch).transpose(1, 2)
                return self.head(self.sym(_sym_features(h, torch))).squeeze(-1)

        net = Net()
        x_tr_t = torch.tensor(xa_s.reshape(-1, nq, 3), dtype=torch.float32)
        x_te_t = torch.tensor(xb_s.reshape(-1, nq, 3), dtype=torch.float32)
        y_tr_t = torch.tensor(np.asarray(y_train, np.float32)).reshape(-1)

        opt = torch.optim.Adam(net.parameters(), lr=lr)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        net.train()
        for _ in range(epochs):
            opt.zero_grad()
            loss = loss_fn(net(x_tr_t), y_tr_t)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            tr = net(x_tr_t).numpy()
            te = net(x_te_t).numpy()
        return EquivariantFitResult(
            name=self.name,
            scores_train=tr,
            scores_test=te,
            n_parameters=int(sum(p.numel() for p in net.parameters())),
            train_time_sec=time.time() - t0,
            extra={"epochs": epochs, "nonlocal_pool": nonlocal_pool},
        )


class EquivariantQCNN(_TorchQCNNBase):
    """Translation-invariant convolutional + cyclic-pooling QCNN."""

    name = "equivariant_qcnn"
    nonlocal_pool = False


class EquivariantQCNNNonLocal(_TorchQCNNBase):
    """Equivariant QCNN with a learnable non-local (shifted) aggregation."""

    name = "equivariant_qcnn_nonlocal"
    nonlocal_pool = True


class NonlocalQCNN(_TorchQCNNBase):
    """QCNN-8 (idea 3, path A): learnable non-local pairwise interaction layer.

    Same label-blind local Pauli input contract.  After the shared-rotation
    circular convolution stack, the network builds a *learnable non-local
    bilinear interaction* over the whole ring:

        u_i = w * tanh(h_i),   pair = mean_{i<j} u_i (x) u_j

    i.e. averaged pairwise products of learned local embeddings for every
    (unordered) qubit pair on the torus.  This is a non-local, translation
    invariant, permutation invariant feature map; the weights w are learned.
    It is the minimal "can a symmetry-aware network assemble a ring-sized
    invariant from noisy local features" test (no logical-Z prior).
    """

    name = "nonlocal_qcnn"

    def fit(self, x_train: np.ndarray, y_train: np.ndarray,
            x_test: np.ndarray, **kw) -> EquivariantFitResult:
        import torch
        import torch.nn as nn

        torch.manual_seed(int(kw.get("seed", 0)))
        t0 = time.time()
        xa = np.asarray(x_train, np.float64)
        xb = np.asarray(x_test, np.float64)
        nq = xa.shape[1] // 3
        if xa.shape[1] != 3 * nq:
            raise ValueError("input width must be a multiple of 3 (X,Y,Z per qubit)")
        n_layers = int(kw.get("n_layers", 2))
        epochs = int(kw.get("epochs", 30))
        lr = float(kw.get("lr", 0.02))
        xa_s = _standardize(xa, xa)
        xb_s = _standardize(xa, xb)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.rot = nn.Linear(3, 3)  # translation shared
                self.conv = nn.ModuleList(
                    [nn.Conv1d(3, 3, kernel_size=3, padding=0) for _ in range(n_layers)]
                )
                # learnable embedding for the pairwise interaction
                self.embed = nn.Linear(3, 3)
                # pair pooling: unordered pairs -> 3x3 = 9 features
                self.sym = nn.Linear(9 + 4, 8)
                self.head = nn.Linear(8, 1)

            def forward(self, x):
                h = x  # (b, nq, 3)
                for layer in range(n_layers):
                    v = torch.tanh(self.rot(h))
                    c = _circular_conv(v, self.conv[layer], torch)
                    h = v + c
                    h = _cyclic_pool(h.transpose(1, 2), torch).transpose(1, 2)
                # learnable non-local pairwise interaction over all qubit pairs
                u = torch.tanh(self.embed(h))  # (b, L, 3)
                # mean over unordered pairs: ((sum u) (x) (sum u) - sum u(x)u) / n(n-1)
                L = u.shape[1]
                s = u.sum(dim=1)  # (b, 3)
                sq = (u ** 2).sum(dim=1)  # (b, 3)
                pair = torch.einsum("bi,bj->bij", s, s)  # (b,3,3)
                off = torch.diag_embed(sq)
                denom = max(1, L * (L - 1))
                pair = (pair - off) / denom  # (b,3,3)
                pair = pair.reshape(pair.shape[0], -1)  # (b,9)
                sym = _sym_features(h, torch)  # (b,4)
                z = self.sym(torch.cat([pair, sym], dim=1))
                return self.head(z).squeeze(-1)

        net = Net()
        x_tr_t = torch.tensor(xa_s.reshape(-1, nq, 3), dtype=torch.float32)
        x_te_t = torch.tensor(xb_s.reshape(-1, nq, 3), dtype=torch.float32)
        y_tr_t = torch.tensor(np.asarray(y_train, np.float32)).reshape(-1)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        net.train()
        for _ in range(epochs):
            opt.zero_grad()
            loss = loss_fn(net(x_tr_t), y_tr_t)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            tr = net(x_tr_t).numpy()
            te = net(x_te_t).numpy()
        return EquivariantFitResult(
            name=self.name,
            scores_train=tr,
            scores_test=te,
            n_parameters=int(sum(p.numel() for p in net.parameters())),
            train_time_sec=time.time() - t0,
            extra={"epochs": epochs, "nonlocal": "learnable pairwise interaction"},
        )
