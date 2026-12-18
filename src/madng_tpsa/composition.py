"""Functional composition of stored TPSA polynomials and coordinate maps."""

from __future__ import annotations

from numbers import Real
from typing import TYPE_CHECKING, overload
from warnings import warn

import numpy as np

from .complex_tpsa import ComplexTpsa
from .map import TpsaMap
from .tensor import TpsaTensor
from .tpsa import Tpsa
from .vector import TpsaVector, TpsaVectorField

if TYPE_CHECKING:
    from collections.abc import Sequence


@overload
def compose(
    first: TpsaMap, second: TpsaMap, /, *maps: TpsaMap, full_order: bool = True
) -> TpsaMap: ...


@overload
def compose(
    first: Tpsa | ComplexTpsa,
    second: TpsaMap,
    /,
    *maps: TpsaMap,
    full_order: bool = True,
) -> Tpsa | ComplexTpsa: ...


@overload
def compose(
    first: TpsaTensor, second: TpsaMap, /, *maps: TpsaMap, full_order: bool = True
) -> TpsaTensor: ...


def compose(
    first: Tpsa | ComplexTpsa | TpsaTensor,
    second: TpsaMap,
    /,
    *maps: TpsaMap,
    full_order: bool = True,
) -> Tpsa | ComplexTpsa | TpsaTensor:
    """Compose from right to left: compose(A, B, C) = A(B(C(z))).

    At least two operands are required. Every operand except the first must
    be a TpsaMap. The first may be a scalar, tensor or map, but not a vector
    field: use substitute() for
    componentwise substitution of a field.

    At each binary step the variable sets must be equal or one a subset of
    the other. Missing map coordinates are identities; arbitrary tensors
    retain their output shape. Names, not positions, identify variables.
    The common descriptor uses the outer operand's ordering followed by
    missing names; parameters are unioned and substituted by identities.
    No implicit coordinate renaming is performed.

    Each binary step uses the common descriptor's order by default.
    Set full_order=False to preserve each outer component's active order.
    A warning is issued for mismatched active or descriptor orders among
    the supplied operands, regardless of full_order. Implicit parameter
    identities do not count as operands. Operands are stored polynomials,
    not certified Taylor jets. Increasing the output order cannot recover
    unknown coefficients. Truncation can make composition non-associative;
    this grouping is part of the definition. The experimental ** operator
    follows the default binary policy.
    """
    if isinstance(first, TpsaVectorField) or not isinstance(first, (Tpsa, ComplexTpsa, TpsaTensor)):
        message = 'First operand must be a scalar TPSA, tensor or map, not a vector field'
        raise TypeError(message)
    maps = (second, *maps)
    if any(not isinstance(mapping, TpsaMap) for mapping in maps):
        message = 'Can only compose with a TpsaMap! All inner operands must be maps'
        raise TypeError(message)
    if isinstance(first, TpsaMap):
        first = first._composition_operand()
    operands = tuple(mapping._composition_operand() for mapping in maps)
    _warn_order_mismatch(first, *operands)
    right = operands[-1]
    for mapping in reversed(operands[:-1]):
        right = _compose_pair(mapping, right, full_order=full_order)
    if isinstance(first, (Tpsa, ComplexTpsa)):
        tensor = TpsaTensor([first], copy=False)
        return _compose_pair(tensor, right, full_order=full_order).flat[0]
    return _compose_pair(first, right, full_order=full_order)


def _warn_order_mismatch(*operands: Tpsa | ComplexTpsa | TpsaTensor) -> None:
    """Warn once for differing allocation or descriptor orders of actual operands."""
    active_orders = {
        component.truncation_order
        for operand in operands
        for component in (operand.flat if isinstance(operand, TpsaTensor) else (operand,))
    }
    descriptor_orders = {operand.descriptor.order for operand in operands}
    if len(active_orders) > 1 or len(descriptor_orders) > 1:
        warn(
            'Composition with mismatched truncation orders: '
            f'active orders {sorted(active_orders)}, '
            f'descriptor orders {sorted(descriptor_orders)}. '
            'Missing Taylor coefficients cannot be recovered by full_order=True.',
            UserWarning,
            stacklevel=3,
        )


@overload
def _compose_pair(outer: TpsaMap, inner: TpsaMap, *, full_order: bool) -> TpsaMap: ...


@overload
def _compose_pair(outer: TpsaTensor, inner: TpsaMap, *, full_order: bool) -> TpsaTensor: ...


def _compose_pair(outer: TpsaTensor, inner: TpsaMap, *, full_order: bool) -> TpsaTensor:
    left_vars = set(outer.descriptor.var_names)
    right_vars = set(inner.descriptor.var_names)
    if not (left_vars <= right_vars or right_vars <= left_vars):
        message = 'Incompatible descriptor variable sets; use change_basis or explicit extension'
        raise ValueError(message)
    common = outer.descriptor.union(inner.descriptor)
    if outer.descriptor is not common:
        if isinstance(outer, TpsaMap):
            outer = outer.extend_descriptor(common)
        elif isinstance(outer, TpsaVector) and left_vars != set(common.var_names):
            # A general vector-valued function keeps its original output count.
            outer = TpsaTensor(outer.flat, copy=False).change_descriptor(common)
        else:
            outer = outer.change_descriptor(common)
    if inner.descriptor is not common:
        inner = inner.extend_descriptor(common)
    if outer.is_complex and not inner.is_complex:
        inner = inner.to_complex()
    elif inner.is_complex and not outer.is_complex:
        outer = outer.to_complex()
    return outer._compose_native(
        inner.size + inner.num_params, inner.pointer_array_with_params, full_order=full_order
    )


def lie_exp(
    generator_or_field: Tpsa | ComplexTpsa | TpsaVectorField,
    map: TpsaMap | None = None,  # noqa: A002
    /,
    *,
    pair_factors: Sequence[float | complex] | None = None,
) -> TpsaMap:
    """Apply a Lie exponential to a coordinate map, or to the identity.

    A scalar f generates the MAD-NG Lie operator :f: = {f, .}.
    A vector field F generates the differential operator F^i d_i.
    With an explicit map M the result is exp(:f:) M or exp(F^i d_i) M;
    this uses native Lie exponentiation, not a separate composition.
    With no map, return the concrete flow map for unit Lie time.
    Pair factors apply only to scalar generators.
    """
    if not isinstance(generator_or_field, (Tpsa, ComplexTpsa, TpsaVectorField)):
        message = 'Expected a scalar TPSA generator or a TpsaVectorField'
        raise TypeError(message)
    if map is not None and not isinstance(map, TpsaMap):
        message = 'map must be a TpsaMap or None'
        raise TypeError(message)
    if isinstance(generator_or_field, TpsaVectorField) and pair_factors is not None:
        message = 'pair_factors apply only to scalar generators, not vector fields'
        raise TypeError(message)
    target = TpsaMap(generator_or_field.descriptor) if map is None else map
    if isinstance(generator_or_field, TpsaVectorField):
        return target.exp_fgrad(generator_or_field)
    return target.exp_poisson(generator_or_field, pair_factors=pair_factors)


def hamiltonian_flow(
    generator: Tpsa | ComplexTpsa,
    t: float = 1,
    map: TpsaMap | None = None,  # noqa: A002
    /,
    *,
    pair_factors: Sequence[float | complex] | None = None,
) -> TpsaMap:
    """Return the time-t Hamiltonian flow, or its action on map M.

    Hamilton's equations use dz/dt = P grad(f). Since MAD-NG's scalar
    Lie generator yields -P grad(f), this is lie_exp(-t * f, map).
    The Hamiltonian is autonomous and t is a finite real scalar.
    """
    if not isinstance(generator, (Tpsa, ComplexTpsa)):
        message = 'Hamiltonian must be a scalar TPSA'
        raise TypeError(message)
    if isinstance(t, (bool, np.bool_)) or not isinstance(t, Real):
        message = 'Hamiltonian flow time must be a real scalar'
        raise TypeError(message)
    if not np.isfinite(float(t)):
        message = 'Hamiltonian flow time must be finite'
        raise ValueError(message)
    return lie_exp(-float(t) * generator, map, pair_factors=pair_factors)
