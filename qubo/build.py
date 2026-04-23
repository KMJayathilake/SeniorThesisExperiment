"""Build XOR-preserving residual QUBO instances."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pipeline.contracts import BPResult, QUBOVariableDescriptor, ResidualQUBOInstance
from qubo.gadgets import encoding_validity_terms, xor_definition_terms, xor_target_terms


@dataclass
class QUBOModel:
    """Quadratic binary model E(x)=offset+sum h_i x_i + sum J_ij x_i x_j."""

    variable_count: int
    offset: float
    linear: dict[int, float]
    quadratic: dict[tuple[int, int], float]

    def add_constant(self, value: float) -> None:
        self.offset += value

    def add_linear(self, i: int, value: float) -> None:
        self.linear[i] = self.linear.get(i, 0.0) + value

    def add_quadratic(self, i: int, j: int, value: float) -> None:
        a, b = (i, j) if i <= j else (j, i)
        self.quadratic[(a, b)] = self.quadratic.get((a, b), 0.0) + value

    def evaluate(self, assignment: np.ndarray) -> float:
        if assignment.ndim != 1 or assignment.size != self.variable_count:
            raise ValueError(
                f"assignment must be 1D with length {self.variable_count}, got {assignment.shape}"
            )
        if not np.isin(assignment, [0, 1]).all():
            raise ValueError("assignment must be binary")
        energy = self.offset
        for i, c in self.linear.items():
            energy += c * float(assignment[i])
        for (i, j), c in self.quadratic.items():
            energy += c * float(assignment[i]) * float(assignment[j])
        return float(energy)


@dataclass(frozen=True)
class QUBOBuildConfig:
    """Penalty and bias scales for residual QUBO."""

    lambda_xor: float = 8.0
    lambda_unary: float = 10.0
    mu_xor: float = 12.0
    lambda_encoding: float = 6.0
    mu_encoding: float = 8.0
    bias_gamma: float = 0.25
    bias_llr_clip: float = 4.0

    def validate(self) -> None:
        if min(
            self.lambda_xor,
            self.lambda_unary,
            self.mu_xor,
            self.lambda_encoding,
            self.mu_encoding,
            self.bias_llr_clip,
        ) <= 0:
            raise ValueError("all penalty scales and bias_llr_clip must be positive")
        if self.bias_gamma < 0:
            raise ValueError("bias_gamma must be non-negative")


@dataclass(frozen=True)
class BuiltResidualQUBO:
    """Assembled residual QUBO with variable mapping metadata."""

    model: QUBOModel
    instance: ResidualQUBOInstance
    residual_to_qubo: np.ndarray  # local residual idx -> qubo idx


def build_residual_qubo(bp_result: BPResult, config: QUBOBuildConfig | None = None) -> BuiltResidualQUBO:
    """Build XOR-preserving QUBO from BP residual output."""
    bp_result.validate()
    if bp_result.reduced_system is None:
        raise ValueError("bp_result.reduced_system must be available before building QUBO")
    cfg = config or QUBOBuildConfig()
    cfg.validate()
    residual = bp_result.reduced_system
    residual.validate()

    variable_map: list[QUBOVariableDescriptor] = []
    residual_to_qubo = np.zeros(residual.residual_index_map.size, dtype=np.int64)

    def alloc(kind: str, local_index: int) -> int:
        idx = len(variable_map)
        variable_map.append(QUBOVariableDescriptor(kind=kind, local_index=local_index))
        return idx

    # Residual bits first.
    for u in range(residual.residual_index_map.size):
        residual_to_qubo[u] = alloc("residual_bit", u)

    chain_count = 0
    product_count = 0
    encoding_count = 0

    model = QUBOModel(variable_count=0, offset=0.0, linear={}, quadratic={})

    # Hard XOR constraints from retained rows.
    for row in residual.reduced_rows:
        q_vars = [int(residual_to_qubo[u]) for u in row.support]
        if len(q_vars) == 2:
            _add_terms(model, *xor_target_terms(q_vars[0], q_vars[1], row.rhs, cfg.lambda_xor))
            continue

        # Ancilla chain for higher-weight XOR.
        a_prev = alloc("chain_ancilla", chain_count)
        chain_count += 1
        w = alloc("product_ancilla", product_count)
        product_count += 1
        _add_terms(
            model,
            *xor_definition_terms(q_vars[0], q_vars[1], a_prev, w, scale=cfg.lambda_xor, mu=cfg.mu_xor),
        )
        for idx in range(2, len(q_vars) - 1):
            a_new = alloc("chain_ancilla", chain_count)
            chain_count += 1
            w = alloc("product_ancilla", product_count)
            product_count += 1
            _add_terms(
                model,
                *xor_definition_terms(a_prev, q_vars[idx], a_new, w, scale=cfg.lambda_xor, mu=cfg.mu_xor),
            )
            a_prev = a_new
        _add_terms(model, *xor_target_terms(a_prev, q_vars[-1], row.rhs, cfg.lambda_xor))

    # Unary constraints from residualization.
    for local_idx, value in residual.unary_fixes.items():
        q = int(residual_to_qubo[local_idx])
        if value == 0:
            model.add_linear(q, cfg.lambda_unary)
        else:
            model.add_constant(cfg.lambda_unary)
            model.add_linear(q, -cfg.lambda_unary)

    # Invalid-codeword penalties only when full coefficient triple remains residual.
    coeff_to_positions: dict[int, dict[int, int]] = {}
    for local_u, global_j in enumerate(residual.residual_index_map.tolist()):
        coeff_id = int(global_j) // 3
        pos = int(global_j) % 3  # 0->b2, 1->b1, 2->b0
        coeff_to_positions.setdefault(coeff_id, {})[pos] = local_u

    for pos_map in coeff_to_positions.values():
        if set(pos_map.keys()) != {0, 1, 2}:
            continue
        b2 = int(residual_to_qubo[pos_map[0]])
        b1 = int(residual_to_qubo[pos_map[1]])
        b0 = int(residual_to_qubo[pos_map[2]])
        w = alloc("encoding_ancilla", encoding_count)
        encoding_count += 1
        _add_terms(
            model,
            *encoding_validity_terms(
                b2,
                b1,
                b0,
                w,
                mu_enc=cfg.mu_encoding,
                lam_enc=cfg.lambda_encoding,
            ),
        )

    # Soft BP bias terms (must remain weaker than hard penalties).
    clipped = np.clip(bp_result.posterior_llr[residual.residual_index_map], -cfg.bias_llr_clip, cfg.bias_llr_clip)
    for local_u, llr in enumerate(clipped.tolist()):
        q = int(residual_to_qubo[local_u])
        model.add_linear(q, cfg.bias_gamma * float(llr))

    model.variable_count = len(variable_map)
    instance = ResidualQUBOInstance(
        residual_system=residual,
        variable_map=tuple(variable_map),
    )
    instance.validate()
    return BuiltResidualQUBO(model=model, instance=instance, residual_to_qubo=residual_to_qubo)


def _add_terms(
    model: QUBOModel,
    constant: float,
    linear: dict[int, float],
    quadratic: dict[tuple[int, int], float],
) -> None:
    model.add_constant(constant)
    for i, c in linear.items():
        model.add_linear(i, c)
    for (i, j), c in quadratic.items():
        model.add_quadratic(i, j, c)

