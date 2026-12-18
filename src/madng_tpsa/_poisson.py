"""Validation of constant, pairwise Poisson tensors."""

from __future__ import annotations

from math import isfinite
from numbers import Complex
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


def normalise_pair_factors(
    factors: Sequence[float | complex], num_pairs: int
) -> tuple[float | complex, ...]:
    """Return finite, nonzero factors, keeping real factors real."""
    if len(factors) != num_pairs:
        message = f'pair_factors must contain exactly {num_pairs} entries'
        raise ValueError(message)
    result: list[float | complex] = []
    for factor in factors:
        if isinstance(factor, bool) or not isinstance(factor, Complex):
            message = 'pair_factors must contain real or complex numbers'
            raise ValueError(message)
        value = complex(factor)
        if not isfinite(value.real) or not isfinite(value.imag) or value == 0:
            message = 'pair_factors must be finite and nonzero'
            raise ValueError(message)
        result.append(value.real if value.imag == 0 else value)
    return tuple(result)
