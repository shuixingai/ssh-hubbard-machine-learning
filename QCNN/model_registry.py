"""Physical model registry: each task owns its lattice, state and label definitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Mapping


@dataclass(frozen=True)
class ModelSpec:
    """A model-specific adapter consumed by the generic pilot runner."""

    name: str
    description: str
    build: Callable[[Mapping[str, object], int], Dict[str, object]]


def build_toric_sector_task(config: Mapping[str, object], seed: int) -> Dict[str, object]:
    """Build a finite periodic toric lattice with two specified logical sectors.

    Geometry is a torus with ``Lx`` by ``Ly`` faces, hence 2*Lx*Ly data qubits.
    Horizontal and vertical links carry logical Z loops, respectively.  The two
    sectors are labelled by the horizontal logical bit.  All physical arrays
    are generated explicitly; no model parameters are placed inside states.
    """
    lx, ly = int(config["lx"]), int(config["ly"])
    if lx < 2 or ly < 2:
        raise ValueError("A toric sector pilot requires lx >= 2 and ly >= 2")
    n = 2 * lx * ly
    return {
        "name": "toric_sector",
        "description": "Periodic toric code; two logical-Z sectors from a stabilizer projection.",
        "lx": lx,
        "ly": ly,
        "n_qubits": n,
        "sector_labels": [0, 1],
        "sector_bit": "logical_Z",
        "generator": "toric_stabilizer_logical_sector",
        "seed": int(seed),
        "logical_cut_mask": (1 << lx) - 1,
    }


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "toric_sector": ModelSpec(
        name="toric_sector",
        description="Toric Code logical-sector pilot",
        build=build_toric_sector_task,
    ),
}


def build_model(name: str, config: Mapping[str, object], seed: int = 0) -> Dict[str, object]:
    """Resolve a model by name and build a JSON-friendly task description."""
    if name not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown model {name!r}; available: {available}")
    task = MODEL_REGISTRY[name].build(config, seed)
    task["model"] = name
    return task
