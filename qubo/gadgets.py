"""Quadratic XOR-preserving gadgets used for QUBO construction."""

from __future__ import annotations


def penalty_xor_target(x: int, y: int, target: int) -> float:
    """Penalty for x xor y = target using quadratic forms."""
    _bit(x, "x")
    _bit(y, "y")
    _bit(target, "target")
    if target == 0:
        return x + y - 2 * x * y
    return 1 - x - y + 2 * x * y


def penalty_product(x: int, y: int, w: int) -> float:
    """Rosenberg product penalty for w = x*y."""
    _bit(x, "x")
    _bit(y, "y")
    _bit(w, "w")
    return x * y - 2 * x * w - 2 * y * w + 3 * w


def penalty_xor_definition(x: int, y: int, a: int, w: int, mu: float) -> float:
    """Quadratic penalty for a = x xor y with Rosenberg product ancilla w=xy."""
    _bit(x, "x")
    _bit(y, "y")
    _bit(a, "a")
    _bit(w, "w")
    if mu <= 0:
        raise ValueError("mu must be positive")
    core = x + y + a - 2 * x * y - 2 * x * a - 2 * y * a + 4 * w * a
    return core + mu * penalty_product(x, y, w)


def penalty_encoding_validity(b2: int, b1: int, b0: int, w: int, mu_enc: float, lam_enc: float) -> float:
    """Quadratic penalty to forbid invalid codeword 111."""
    _bit(b2, "b2")
    _bit(b1, "b1")
    _bit(b0, "b0")
    _bit(w, "w")
    if mu_enc <= 0 or lam_enc <= 0:
        raise ValueError("mu_enc and lam_enc must be positive")
    return mu_enc * penalty_product(b2, b1, w) + lam_enc * w * b0


def xor_target_terms(x: int, y: int, target: int, scale: float) -> tuple[float, dict[int, float], dict[tuple[int, int], float]]:
    """Return (constant, linear, quadratic) terms for x xor y = target."""
    _bit(target, "target")
    if scale <= 0:
        raise ValueError("scale must be positive")
    linear: dict[int, float] = {}
    quad: dict[tuple[int, int], float] = {}
    const = 0.0
    if target == 0:
        _add_linear(linear, x, scale)
        _add_linear(linear, y, scale)
        _add_quad(quad, x, y, -2.0 * scale)
    else:
        const += scale
        _add_linear(linear, x, -scale)
        _add_linear(linear, y, -scale)
        _add_quad(quad, x, y, 2.0 * scale)
    return const, linear, quad


def xor_definition_terms(
    x: int,
    y: int,
    a: int,
    w: int,
    *,
    scale: float,
    mu: float,
) -> tuple[float, dict[int, float], dict[tuple[int, int], float]]:
    """Return quadratic terms for a = x xor y with Rosenberg product ancilla."""
    if scale <= 0 or mu <= 0:
        raise ValueError("scale and mu must be positive")
    linear: dict[int, float] = {}
    quad: dict[tuple[int, int], float] = {}
    const = 0.0

    _add_linear(linear, x, scale)
    _add_linear(linear, y, scale)
    _add_linear(linear, a, scale)
    _add_linear(linear, w, scale * 3.0 * mu)

    _add_quad(quad, x, y, scale * (-2.0 + mu))
    _add_quad(quad, x, a, scale * -2.0)
    _add_quad(quad, y, a, scale * -2.0)
    _add_quad(quad, w, a, scale * 4.0)
    _add_quad(quad, x, w, scale * -2.0 * mu)
    _add_quad(quad, y, w, scale * -2.0 * mu)
    return const, linear, quad


def encoding_validity_terms(
    b2: int,
    b1: int,
    b0: int,
    w: int,
    *,
    mu_enc: float,
    lam_enc: float,
) -> tuple[float, dict[int, float], dict[tuple[int, int], float]]:
    """Return quadratic terms forbidding invalid 111 with ancilla w=b2*b1."""
    if mu_enc <= 0 or lam_enc <= 0:
        raise ValueError("mu_enc and lam_enc must be positive")
    linear: dict[int, float] = {}
    quad: dict[tuple[int, int], float] = {}
    const = 0.0
    _add_linear(linear, w, 3.0 * mu_enc)
    _add_quad(quad, b2, b1, mu_enc)
    _add_quad(quad, b2, w, -2.0 * mu_enc)
    _add_quad(quad, b1, w, -2.0 * mu_enc)
    _add_quad(quad, w, b0, lam_enc)
    return const, linear, quad


def _bit(value: int, name: str) -> None:
    if value not in (0, 1):
        raise ValueError(f"{name} must be 0 or 1, got {value}")


def _add_linear(linear: dict[int, float], i: int, coeff: float) -> None:
    linear[i] = linear.get(i, 0.0) + coeff


def _add_quad(quad: dict[tuple[int, int], float], i: int, j: int, coeff: float) -> None:
    a, b = (i, j) if i <= j else (j, i)
    quad[(a, b)] = quad.get((a, b), 0.0) + coeff

