"""Functional composition of stored TPSA polynomials and coordinate maps."""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

from .complex_tpsa import ComplexTpsa
from .map import TpsaMap
from .tensor import TpsaTensor
from .tpsa import Tpsa
from .vector import TpsaVector, TpsaVectorField

if TYPE_CHECKING:
    from collections.abc import Sequence


@overload
def compose(first: TpsaMap, *maps: TpsaMap, full_order: bool = False) -> TpsaMap: ...


@overload
def compose(
    first: Tpsa | ComplexTpsa, *maps: TpsaMap, full_order: bool = False
) -> Tpsa | ComplexTpsa: ...


@overload
def compose(first: TpsaTensor, *maps: TpsaMap, full_order: bool = False) -> TpsaTensor: ...


def compose(
    first: Tpsa | ComplexTpsa | TpsaTensor, *maps: TpsaMap, full_order: bool = False
) -> Tpsa | ComplexTpsa | TpsaTensor:
    """Compose from right to left: compose(A, B, C) = A(B(C(z))).

    Every operand except the first must be a TpsaMap. The first may be a
    scalar, tensor or map, but not a vector field: use substitute() for
    componentwise substitution of a field.

    At each binary step the variable sets must be equal or one a subset of
    the other. Missing map coordinates are identities; arbitrary tensors
    retain their output shape. Names, not positions, identify variables.
    The common descriptor uses the outer operand's ordering followed by
    missing names; parameters are unioned and substituted by identities.
    No implicit coordinate renaming is performed.

    Each binary step preserves the outer polynomial's active orders, or
    uses the common descriptor order when full_order=True. Operands are
    stored polynomials, not certified Taylor jets. Truncation can make
    composition non-associative; this grouping is part of the definition.
    A single operand returns an independent copy (optionally lifted).
    The experimental ** operator follows the default binary policy.
    """
    if isinstance(first, TpsaVectorField) or not isinstance(first, (Tpsa, ComplexTpsa, TpsaTensor)):
        message = 'First operand must be a scalar TPSA, tensor or map, not a vector field'
        raise TypeError(message)
    if any(not isinstance(mapping, TpsaMap) for mapping in maps):
        message = 'Can only compose with a TpsaMap! All inner operands must be maps'
        raise TypeError(message)
    if isinstance(first, TpsaMap):
        first = first._composition_operand()
    if not maps:
        if full_order:
            return first.change_descriptor(
                first.descriptor, truncation_order=first.descriptor.order
            )
        return first.copy()
    right = maps[-1]._composition_operand()
    for mapping in reversed(maps[:-1]):
        right = _compose_pair(mapping._composition_operand(), right, full_order=full_order)
    if isinstance(first, (Tpsa, ComplexTpsa)):
        tensor = TpsaTensor([first], copy=False)
        return _compose_pair(tensor, right, full_order=full_order).flat[0]
    return _compose_pair(first, right, full_order=full_order)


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


def exp_poisson(
    generator: Tpsa | ComplexTpsa, *, pair_factors: Sequence[float | complex] | None = None
) -> TpsaMap:
    """Return the coordinate map exp(:generator:) I, using MAD-NG's sign.

    This is a concrete map, not a deferred operator or a scalar exponential.
    For a centred map and compatible order policy, compose(M, exp_poisson(f))
    is the pullback of M by this flow (M.exp_poisson(f)).
    """
    if not isinstance(generator, (Tpsa, ComplexTpsa)):
        message = 'Generator must be a scalar TPSA'
        raise TypeError(message)
    return TpsaMap(generator.descriptor).exp_poisson(generator, pair_factors=pair_factors)
