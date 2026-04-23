"""Deterministic Multi-Qubit Correction (MQC) style pairwise reduction."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Sequence

import numpy as np


def binary_to_spin(x: int) -> int:
    return 1 if int(x) == 1 else -1


def spin_to_binary(z: int) -> int:
    return 1 if int(z) == 1 else 0


def assignment_binary_to_spin_vec(sample: Sequence[int]) -> np.ndarray:
    arr = np.asarray(sample, dtype=np.int8)
    return 2 * arr.astype(np.int8) - 1


def assignment_spin_to_binary_vec(z: np.ndarray) -> np.ndarray:
    return ((z.astype(np.int8) + 1) // 2).astype(np.int8)


def _normalize_ising_j(J: dict[tuple[int, int], float]) -> dict[tuple[int, int], float]:
    out: dict[tuple[int, int], float] = {}
    for (a, b), v in J.items():
        if abs(v) < 1e-15:
            continue
        i, j = (a, b) if a <= b else (b, a)
        out[(i, j)] = out.get((i, j), 0.0) + float(v)
    return out


def ising_energy(
    z: dict[int, int],
    h: dict[int, float],
    J: dict[tuple[int, int], float],
    offset: float = 0.0,
) -> float:
    e = float(offset)
    for i, zi in z.items():
        e += float(h.get(i, 0.0)) * float(zi)
    for (i, j), jij in J.items():
        e += float(jij) * float(z[i]) * float(z[j])
    return float(e)


def bqm_to_ising(bqm: Any) -> tuple[dict[int, float], dict[tuple[int, int], float], float]:
    """Return h, J, offset in Ising (-1/+1) convention via dimod."""
    h, J, off = bqm.to_ising()
    h_dict = {int(k): float(v) for k, v in h.items()}
    J_dict = _normalize_ising_j({(int(a), int(b)): float(v) for (a, b), v in J.items()})
    return h_dict, J_dict, float(off)


def reduce_pair_spin(
    z1: dict[int, int],
    z2: dict[int, int],
    h: dict[int, float],
    J: dict[tuple[int, int], float],
) -> dict[int, int]:
    """MQC pairwise reduction in Ising space; output is not worse than z1 in energy (typical MQC)."""
    variables = set(z1.keys()) | set(z2.keys())
    for i in list(h.keys()):
        variables.add(int(i))
    for (a, b) in J.keys():
        variables.add(int(a))
        variables.add(int(b))

    D = {i for i in variables if i in z1 and i in z2 and int(z1[i]) != int(z2[i])}
    if not D:
        return dict(z1)

    # Undirected graph on D: edge if quadratic coupling between i and j both in D
    adj: dict[int, set[int]] = defaultdict(set)
    for (a, b), val in J.items():
        if abs(val) < 1e-15:
            continue
        if a in D and b in D:
            adj[a].add(b)
            adj[b].add(a)

    # Connected components of D
    seen: set[int] = set()
    components: list[set[int]] = []
    for start in sorted(D):
        if start in seen:
            continue
        stack = [start]
        comp: set[int] = set()
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            comp.add(u)
            for v in adj[u]:
                if v in D and v not in seen:
                    stack.append(v)
        components.append(comp)

    # Influences computed from parent z1 only (disjoint flips commute).
    z_out = dict(z1)
    for C in components:
        influence = 0.0
        for i in C:
            influence += float(h.get(i, 0.0)) * float(z1[i])
        for i in C:
            for j in variables:
                if j in C:
                    continue
                jpair = (i, j) if i <= j else (j, i)
                jij = J.get(jpair)
                if jij is None:
                    continue
                influence += float(jij) * float(z1[i]) * float(z1[j])
        if influence > 0:
            for i in C:
                z_out[i] = -int(z_out[i])
    return z_out


def _as_binary_bqm(bqm: Any) -> Any:
    """MQC energy / reduction assumes BINARY vartype (matches thesis QUBO)."""
    import dimod

    if bqm.vartype is dimod.BINARY:
        return bqm
    return bqm.change_vartype(dimod.BINARY)


def reduce_pair_binary(
    x1: np.ndarray,
    x2: np.ndarray,
    variable_ids: Sequence[int],
    bqm: Any,
) -> np.ndarray:
    """Reduce two binary samples (same variable order as variable_ids)."""
    bqm = _as_binary_bqm(bqm)
    h, J, _ = bqm_to_ising(bqm)
    z1 = {int(variable_ids[k]): int(binary_to_spin(int(x1[k]))) for k in range(len(variable_ids))}
    z2 = {int(variable_ids[k]): int(binary_to_spin(int(x2[k]))) for k in range(len(variable_ids))}
    zr = reduce_pair_spin(z1, z2, h, J)
    out = np.zeros(len(variable_ids), dtype=np.int8)
    for k, v in enumerate(variable_ids):
        out[k] = spin_to_binary(zr[int(v)])
    return out


def reduce_pair_binary_symmetric(
    x1: np.ndarray,
    x2: np.ndarray,
    variable_ids: Sequence[int],
    bqm: Any,
) -> np.ndarray:
    """Pairwise MQC from both parent orders; return assignment with lowest BQM energy."""
    bqm = _as_binary_bqm(bqm)
    r12 = reduce_pair_binary(x1, x2, variable_ids, bqm)
    r21 = reduce_pair_binary(x2, x1, variable_ids, bqm)
    candidates = [x1, x2, r12, r21]
    energies = [energy_binary_array(c, variable_ids, bqm) for c in candidates]
    best = int(np.argmin(energies))
    return np.asarray(candidates[best], dtype=np.int8).copy()


def energy_binary_array(sample: np.ndarray, variable_ids: Sequence[int], bqm: Any) -> float:
    """BQM energy for a binary vector aligned to variable_ids."""
    bqm = _as_binary_bqm(bqm)
    s = {int(variable_ids[i]): int(sample[i]) for i in range(len(variable_ids))}
    return float(bqm.energy(s))


def mqc_reduce_samples(
    samples: list[np.ndarray],
    variable_ids: Sequence[int],
    bqm: Any,
    *,
    pairing: str = "adjacent",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Repeated halving: pairwise reduce until one sample remains (deterministic).

    Parameters
    ----------
    samples : list of 1D binary arrays
    variable_ids : BQM variable order
    bqm : dimod.BinaryQuadraticModel
    pairing : 'adjacent' pairs (0,1),(2,3),... or 'first_last' (0,n-1),(1,n-2),...
    """
    if not samples:
        raise ValueError("mqc_reduce_samples: empty samples")
    layer = [np.asarray(s, dtype=np.int8).copy() for s in samples]
    diag: dict[str, Any] = {"layers": []}

    round_id = 0
    while len(layer) > 1:
        n = len(layer)
        next_layer: list[np.ndarray] = []
        energies_before = [energy_binary_array(s, variable_ids, bqm) for s in layer]

        if pairing == "first_last":
            i, j = 0, n - 1
            while i < j:
                next_layer.append(
                    reduce_pair_binary_symmetric(layer[i], layer[j], variable_ids, bqm)
                )
                i += 1
                j -= 1
            if i == j:
                next_layer.append(layer[i].copy())
        else:
            # adjacent
            k = 0
            while k < n:
                if k + 1 < n:
                    next_layer.append(
                        reduce_pair_binary_symmetric(layer[k], layer[k + 1], variable_ids, bqm)
                    )
                    k += 2
                else:
                    next_layer.append(layer[k].copy())
                    k += 1

        diag["layers"].append(
            {
                "round": round_id,
                "size_in": n,
                "size_out": len(next_layer),
                "min_energy_in": float(min(energies_before)) if energies_before else None,
            }
        )
        layer = next_layer
        round_id += 1

    final = layer[0]
    diag["final_energy"] = float(energy_binary_array(final, variable_ids, bqm))
    return final, diag
