"""QCNN-9 (idea 3, path B): framework following arXiv:2606.28199.

Paper: "Hybrid quantum-classical neural network for sample-efficient
recognition of topological phases" (Hoffmann et al., 2026-06-26).

Pipeline in the paper:
    |psi> --U(phi) (shallow parametrized quantum circuit)-->
          computational-basis measurement (bitstrings x) -->
          classical feed-forward network -> y(x) in [0, 1]

Training is a two-level loop:
    inner: train the classical network w with Adam, giving residual cost C_res
    outer: evolutionary strategy updates phi (re-measuring a batch of bitstrings
           for every perturbation).

This module implements the *framework only* (no ED / tensor-network state
preparation and no paper-scale runs).  It expects precomputed state vectors
``(n_states, 2^n_qubits)`` and a user-supplied ``rotation`` callable that
maps ``(params,)`` to a ``(2^n, 2^n)`` complex unitary ``U(phi)``.  A minimal
depth-1 placeholder circuit ``placeholder_circuit(n_qubits)`` is provided so
the wiring can be smoke-tested; it is NOT the paper's reversed surface-code
prepare circuit (depth O(sqrt N)).

Everything is plain numpy and runs on CPU.

Known limitation (framework level, on purpose): ``Pauli6ClassicalBaseline``
currently uses a stand-in sampler (Z-basis shots + fair coin flip per
qubit/shot), NOT the paper's random single-qubit Pauli-6 POVM.  Replace
``_pauli6_shots`` with a real axis-rotation sampler before quoting any
baseline-vs-hybrid numbers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Parametrized circuit (user-supplied unitary)
# ---------------------------------------------------------------------------

class _PlaceholderRotation:
    """Callable ``U(phi)``: ``rot.rotation(phi)`` gives the (2^n, 2^n) matrix,
    ``rot.apply_circuit(phi, state)`` applies U(phi) in O(2^n) to one vector.
    """

    def __init__(self, apply_circuit, rotation):
        self.apply_circuit = apply_circuit
        self.rotation = rotation

    def __call__(self, phi: np.ndarray) -> np.ndarray:
        return self.rotation(phi)


def placeholder_circuit(n_qubits: int, n_layers: int = 1):
    """A minimal R_y(phi) + ring-CZ(phi) circuit (framework wiring only).

    Returns ``(rotation, n_params)`` where ``rotation(phi)`` yields a
    ``(2^n, 2^n)`` complex unitary; ``rotation.apply_circuit(phi, state)``
    is the O(2^n) vector path used during measurement.  This is a stand-in
    for the paper's problem-specific reversed surface-code circuit, not a
    reproduction of it.
    """
    n = int(n_qubits)

    def _ry(theta: float) -> np.ndarray:
        c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
        return np.array([[c, -s], [s, c]], dtype=np.complex128)

    def _cz(phi: float) -> np.ndarray:
        return np.diag([1, 1, 1, np.exp(1j * phi)]).astype(np.complex128)

    n_params = n_layers * (n + n)  # one R_y per qubit + one ring CZ per qubit

    def apply_single(u: np.ndarray, state: np.ndarray, q: int, gate: np.ndarray) -> np.ndarray:
        v = state.reshape((2,) * n)
        v = np.tensordot(gate, v, axes=([1], [q]))
        v = np.moveaxis(v, 0, q)
        return v.reshape(-1)

    def apply_two(u: np.ndarray, state: np.ndarray, q1: int, q2: int, gate: np.ndarray) -> np.ndarray:
        v = state.reshape((2,) * n)
        g = gate.reshape(2, 2, 2, 2)
        v = np.tensordot(g, v, axes=([2, 3], [q1, q2]))
        v = np.moveaxis(v, [0, 1], [q1, q2])
        return v.reshape(-1)

    def apply_circuit(phi: np.ndarray, state: np.ndarray) -> np.ndarray:
        """Apply U(phi) to one state vector (2^n,) in a fixed gate order."""
        p = np.asarray(phi, dtype=np.float64).reshape(n_layers, 2, n)
        v = np.asarray(state, dtype=np.complex128).copy()
        for layer in range(n_layers):
            for q in range(n):
                v = apply_single(v, v, q, _ry(p[layer, 0, q]))
            for q in range(n):
                v = apply_two(v, v, q, (q + 1) % n, _cz(p[layer, 1, q]))
        return v

    def rotation(phi: np.ndarray) -> np.ndarray:
        """Explicit unitary U(phi) as a (2^n, 2^n) matrix.

        Materialising the matrix is only for small n (smoke / checks);
        ``apply_circuit`` is the O(2^n) path used during measurement.
        """
        dim = 1 << n
        cols = [apply_circuit(phi, np.eye(dim, dtype=np.complex128)[:, j]) for j in range(dim)]
        return np.stack(cols, axis=1)

    return _PlaceholderRotation(apply_circuit, rotation), n_params


# ---------------------------------------------------------------------------
# 2. Measurement / sampling
# ---------------------------------------------------------------------------

def sample_bitstrings(probs: np.ndarray, n_shots: int, rng: np.random.Generator) -> np.ndarray:
    """Draw bitstrings from probability vector ``probs`` (length 2^n)."""
    p = np.asarray(probs, dtype=np.float64)
    p = p / p.sum()
    dim = p.shape[0]
    idx = rng.choice(dim, size=n_shots, p=p)
    n = int(round(np.log2(dim)))
    bits = ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.float64)
    return bits  # (n_shots, n) in {0,1}


def measure_counts(states: np.ndarray, rotation: Optional[Callable], phi: Optional[np.ndarray],
                   n_shots: int, seed: int) -> np.ndarray:
    """Measure ``U(phi)|psi>`` in the computational basis.

    Returns ``(n_states, n_shots, n_qubits)`` bitstrings of rotated states.
    In the paper the classical network is fed bitstrings in {-1,+1}; we keep
    {0,1} here and convert in the head.
    """
    data = np.asarray(states, dtype=np.complex128)
    if data.ndim == 1:
        data = data[None, :]
    dim = data.shape[1]
    n = int(round(np.log2(dim)))
    rng = np.random.default_rng(seed)
    apply = getattr(rotation, "apply_circuit", None) if rotation is not None else None
    out = []
    for psi in data:
        if rotation is None:
            v = psi
        elif apply is not None:
            v = apply(phi, psi)
        else:
            v = rotation(phi) @ psi
        probs = np.abs(v) ** 2
        out.append(sample_bitstrings(probs, n_shots, rng))
    return np.stack(out, axis=0)


# ---------------------------------------------------------------------------
# 3. Classical head (small numpy MLP with Adam)
# ---------------------------------------------------------------------------

@dataclass
class HeadResult:
    loss: float
    w: list
    history: list = field(default_factory=list)


class ClassicalHead:
    """1 hidden ReLU layer + sigmoid output, numpy + manual Adam."""

    def __init__(self, n_in: int, n_hidden: int = 32, lr: float = 0.01, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 1.0 / np.sqrt(n_in), size=(n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, 1.0 / np.sqrt(n_hidden), size=(n_hidden, 1))
        self.b2 = np.zeros(1)
        self.lr = lr
        self.m = [np.zeros_like(p) for p in self._params()]
        self.v = [np.zeros_like(p) for p in self._params()]
        self.t = 0

    def _params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    @staticmethod
    def _sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = np.maximum(x @ self.W1 + self.b1, 0.0)
        logits = h @ self.W2 + self.b2
        return self._sigmoid(logits).reshape(-1)

    def fit(self, x: np.ndarray, y: np.ndarray, epochs: int = 100,
            bce: bool = True) -> HeadResult:
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        hist = []
        for _ in range(int(epochs)):
            h_pre = x @ self.W1 + self.b1
            h = np.maximum(h_pre, 0.0)
            p = self._sigmoid((h @ self.W2 + self.b2).reshape(-1))
            loss = float(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)))
            hist.append(loss)
            # gradients of BCE wrt logits
            g_logit = (p - y).reshape(-1, 1)
            gW2 = h.T @ g_logit
            gb2 = g_logit.sum(axis=0)
            g_h = g_logit @ self.W2.T
            g_h[h_pre <= 0] = 0.0
            gW1 = x.T @ g_h
            gb1 = g_h.sum(axis=0)
            grads = [gW1, gb1, gW2, gb2]
            self.t += 1
            for i, (param, g) in enumerate(zip(self._params(), grads)):
                self.m[i] = 0.9 * self.m[i] + 0.1 * g
                self.v[i] = 0.999 * self.v[i] + 0.001 * (g ** 2)
                mhat = self.m[i] / (1 - 0.9 ** self.t)
                vhat = self.v[i] / (1 - 0.999 ** self.t)
                param -= self.lr * mhat / (np.sqrt(vhat) + 1e-8)
        return HeadResult(loss=hist[-1] if hist else 0.0, w=self._params(), history=hist)

    def bce(self, x: np.ndarray, y: np.ndarray) -> float:
        p = self.forward(x)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        return float(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)))


# ---------------------------------------------------------------------------
# 4. Outer loop: evolutionary strategy on phi
# ---------------------------------------------------------------------------

@dataclass
class ESConfig:
    n_params: int
    n_pop: int = 10
    n_iter: int = 50
    sigma: float = 0.04 * np.pi
    lr: Optional[float] = None  # default sigma**2
    seed: int = 0


@dataclass
class HybridQNNResult:
    phi: np.ndarray
    cost_history: list
    head: ClassicalHead
    n_shots_total: int = 0
    elapsed_sec: float = 0.0


class HybridQNNClassifier:
    """Two-level trainer: inner classical head, outer ES on circuit params.

    ``states`` is a list of ``(n_states, 2^n)`` arrays grouped by class
    ``[states_label0, states_label1]``.  The inner cost is the mean BCE over the
    two classes of measured bitstrings; the outer ES updates ``phi``.
    """

    def __init__(self, rotation: Callable[[np.ndarray], np.ndarray], n_params: int,
                 es: Optional[ESConfig] = None, head_hidden: int = 32,
                 head_lr: float = 0.01, seed: int = 0):
        self.rotation = rotation
        self.n_params = int(n_params)
        self.es = es or ESConfig(n_params=self.n_params, seed=seed)
        self.head_hidden = int(head_hidden)
        self.head_lr = float(head_lr)
        self.seed = int(seed)
        self.phi = np.zeros(self.n_params)
        self.head: Optional[ClassicalHead] = None  # built in train() once n_qubits is known

    # -- bitstring -> +/-1 features -----------------------------------------
    @staticmethod
    def _featurize(bits: np.ndarray) -> np.ndarray:
        return 2.0 * np.asarray(bits, dtype=np.float64) - 1.0

    def _cost(self, phi: np.ndarray, data_by_class: Sequence[np.ndarray],
              n_shots: int, seed: int, head: ClassicalHead,
              inner_epochs: int) -> Tuple[float, ClassicalHead]:
        """Residual cost C_res(phi) after inner training of the classical head."""
        xs, ys = [], []
        for label, states in enumerate(data_by_class):
            bits = measure_counts(states, self.rotation, phi, n_shots, seed + label)
            feats = self._featurize(bits)  # (n_states, n_shots, n_qubits)
            n_s, n_sh, n_q = feats.shape
            xs.append(feats.reshape(-1, n_q))
            ys.append(np.full(n_s * n_sh, float(label)))
        x_all = np.concatenate(xs, axis=0)
        # subsample if huge is left to caller via n_shots
        y_all = np.concatenate(ys, axis=0)
        head.fit(x_all, y_all, epochs=inner_epochs)
        res = self._residual_cost(head, data_by_class, phi, n_shots, seed)
        return res, head

    def _residual_cost(self, head: ClassicalHead, data_by_class: Sequence[np.ndarray],
                       phi: np.ndarray, n_shots: int, seed: int) -> float:
        costs = []
        for label, states in enumerate(data_by_class):
            bits = measure_counts(states, self.rotation, phi, n_shots, seed + 100 + label)
            feats = self._featurize(bits).reshape(-1, bits.shape[-1])
            p = head.forward(feats)
            y = np.full(p.shape[0], float(label))
            costs.append(float(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))))
        return float(np.mean(costs))

    def train(self, data_by_class: Sequence[np.ndarray], n_shots: int = 64,
              inner_epochs: int = 30, n_iter: Optional[int] = None,
              seed: Optional[int] = None) -> HybridQNNResult:
        t0 = time.time()
        rng = np.random.default_rng(self.seed if seed is None else seed)
        if not data_by_class or len(data_by_class[0]) == 0:
            raise ValueError("data_by_class must contain state arrays")
        n_q = int(round(np.log2(np.asarray(data_by_class[0]).shape[1])))
        self.head = ClassicalHead(n_in=n_q, n_hidden=self.head_hidden,
                                  lr=self.head_lr, seed=self.seed)
        n_iter = self.es.n_iter if n_iter is None else n_iter
        lr = self.es.lr if self.es.lr is not None else self.es.sigma ** 2
        phi = self.phi.copy()
        history = []
        total_shots = 0
        for it in range(int(n_iter)):
            # evaluate current phi
            res, self.head = self._cost(phi, data_by_class, n_shots, self.seed + it,
                                        self.head, inner_epochs)
            history.append(res)
            total_shots += sum(len(s) for s in data_by_class) * n_shots
            # ES: sample perturbations, evaluate residual cost, update
            grads = np.zeros_like(phi)
            base_cost = res
            for k in range(self.es.n_pop):
                delta = rng.normal(0.0, self.es.sigma, size=self.n_params)
                c_plus, _ = self._cost(phi + delta, data_by_class, n_shots,
                                       self.seed + 1000 + it * self.es.n_pop + k,
                                       self.head, inner_epochs)
                total_shots += sum(len(s) for s in data_by_class) * n_shots
                grads += (c_plus - base_cost) * delta
            phi = phi - lr * grads / max(1, self.es.n_pop) / max(1e-12, self.es.sigma)
        self.phi = phi
        return HybridQNNResult(phi=phi, cost_history=history, head=self.head,
                               n_shots_total=total_shots,
                               elapsed_sec=time.time() - t0)

    def score(self, states: np.ndarray, n_shots: int, seed: int = 0) -> np.ndarray:
        if self.head is None:
            raise RuntimeError("train() must be called before score()")
        bits = measure_counts(states, self.rotation, self.phi, n_shots, seed)
        feats = self._featurize(bits).reshape(-1, bits.shape[-1])
        p = self.head.forward(feats).reshape(bits.shape[0], n_shots)
        return p.mean(axis=1)


# ---------------------------------------------------------------------------
# 5. Classical baseline (random Pauli-6 measurement + same head)
# ---------------------------------------------------------------------------

class Pauli6ClassicalBaseline:
    """Random single-qubit Pauli-6 measurement + classical head (paper baseline)."""

    def __init__(self, n_qubits: int, head_hidden: int = 32, head_lr: float = 0.01,
                 seed: int = 0):
        self.n_qubits = int(n_qubits)
        self.head_hidden = int(head_hidden)
        self.head_lr = float(head_lr)
        self.seed = int(seed)
        self.head = ClassicalHead(n_in=self.n_qubits, n_hidden=head_hidden,
                                  lr=head_lr, seed=seed)

    def _pauli6_shots(self, states: np.ndarray, n_shots: int, rng: np.random.Generator) -> np.ndarray:
        """One random single-qubit Pauli basis per qubit, then Z-basis readout.

        This is a lightweight stand-in: it does not implement full Pauli-6
        POVM rotation of an arbitrary state (that needs single-qubit axis
        rotations); for the framework-level baseline we instead sample the
        computational-basis distribution and randomize bits at the measurement
        axis level.  Replace with a full axis-rotation sampler when real ED
        states are wired in.
        """
        # Stand-in, NOT the paper's Pauli-6 POVM: Z-basis shots with a fair coin
        # flip per qubit+shot. It only exercises the wiring of the baseline.
        bits = measure_counts(states, None, None, n_shots, int(rng.integers(1 << 30)))
        flip = rng.random(bits.shape) < 0.5
        return np.where(flip, 1.0 - bits, bits)

    def fit(self, data_by_class: Sequence[np.ndarray], n_shots: int = 64,
            epochs: int = 50, seed: int = 0) -> float:
        rng = np.random.default_rng(seed)
        xs, ys = [], []
        for label, states in enumerate(data_by_class):
            bits = self._pauli6_shots(states, n_shots, rng)
            feats = 2.0 * bits - 1.0
            xs.append(feats.reshape(-1, self.n_qubits))
            ys.append(np.full(feats.shape[0] * feats.shape[1], float(label)))
        x = np.concatenate(xs, axis=0)
        y = np.concatenate(ys, axis=0)
        r = self.head.fit(x, y, epochs=epochs)
        return r.loss

    def score(self, states: np.ndarray, n_shots: int = 64, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        bits = self._pauli6_shots(states, n_shots, rng)
        feats = 2.0 * bits - 1.0
        p = self.head.forward(feats.reshape(-1, self.n_qubits)).reshape(bits.shape[0], n_shots)
        return p.mean(axis=1)
