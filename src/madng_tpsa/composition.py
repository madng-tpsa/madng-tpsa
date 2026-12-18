"""Functional composition and Lie transformations of TPSA coordinate maps."""

from __future__ import annotations

from numbers import Real
from typing import TYPE_CHECKING, overload
from warnings import warn

import numpy as np

from ._cffi import ffi, lib
from .complex_tpsa import ComplexTpsa
from .map import TpsaMap
from .tensor import TpsaTensor, _align_descriptors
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
    target = TpsaMap(generator_or_field.descriptor) if map is None else map._composition_operand()
    if isinstance(generator_or_field, TpsaVectorField):
        field, target, complex_needed = _align_descriptors(
            generator_or_field, target, extend_left=True, extend_right=True
        )
    else:
        generator, target, complex_needed = _align_descriptors(
            generator_or_field, target, extend_left=False, extend_right=True
        )
        # Align before converting to a field, so descriptor limits and the
        # canonical pair ordering are the same as for the target map.
        field = TpsaVectorField.from_generator(generator, pair_factors=pair_factors)
        if field.is_complex and not complex_needed:
            target = target.to_complex()
            complex_needed = True
    return _exp_fgrad(field, target, complex_needed=complex_needed)


def _exp_fgrad(
    left: TpsaVectorField[Tpsa] | TpsaVectorField[ComplexTpsa],
    right: TpsaMap[Tpsa] | TpsaMap[ComplexTpsa],
    *,
    complex_needed: bool,
) -> TpsaMap[Tpsa] | TpsaMap[ComplexTpsa]:
    """Exponentiate an aligned vector field on an aligned target map."""
    if complex_needed:
        result = [
            left.descriptor.complex_zero(order=left.descriptor.order) for _ in range(left.num_vars)
        ]
        protected_call = lib.madng_ctpsa_protected_map_binary_call
        func = lib.mad_ctpsa_exppb
    else:
        result = [left.descriptor.zero(order=left.descriptor.order) for _ in range(left.num_vars)]
        protected_call = lib.madng_tpsa_protected_map_binary_call
        func = lib.mad_tpsa_exppb
    status = protected_call(
        func,
        left.num_vars,
        left.pointer_array,
        right.num_vars,
        right.pointer_array,
        ffi.new('void*[]', [t.ptr for t in result]),
    )
    if status:
        left.flat[0]._raise_mad_error()
    return right._new_like(result)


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


def lie_log_field(
    mapping: TpsaMap,
    initial_guess: TpsaVectorField[Tpsa] | TpsaVectorField[ComplexTpsa] | None = None,
    *,
    validate: bool = True,
    atol: float = 1e-12,
    rtol: float = 1e-10,
) -> TpsaVectorField[Tpsa] | TpsaVectorField[ComplexTpsa]:
    """Compute a native vector-field logarithm of this coordinate map.

    On the selected logarithm branch, lie_log_field(lie_exp(F)) recovers F.

    When ``validate=True`` (default), re-exponentiate the field and
    compare **every represented TPSA coefficient** against the input map.
    A native operation returning successfully is not proof of convergence.

    No symplecticity or Hamiltonian condition is required: a general
    vector field may be the logarithm of a non-symplectic coordinate map.
    ``initial_guess`` is a *vector-field* guess for the MAD-NG iteration,
    not a physical reference map.

    MAD-NG's logarithm is iterative and is most reliable for maps near
    the identity. Even when validation passes, it proves a numerical
    round trip at the retained TPSA order, not global logarithm existence
    or uniqueness. Set ``validate=False`` to avoid re-exponentiation when
    a higher-level normal-form algorithm checks reconstruction itself.
    """
    if not isinstance(mapping, TpsaMap):
        message = 'Expected a TpsaMap for the Lie logarithm'
        raise TypeError(message)
    mapping = mapping._composition_operand()
    if not np.isfinite(atol) or not np.isfinite(rtol) or atol < 0 or rtol < 0:
        err_mess = 'Validation tolerances must be finite and non-negative'
        raise ValueError(err_mess)
    if initial_guess is not None and not isinstance(initial_guess, TpsaVectorField):
        err_mess = f'Map initial_guess must be a TpsaVectorField! Got {type(initial_guess)}'
        raise TypeError(err_mess)
    if initial_guess is None:
        left = mapping
        right = None
        complex_needed = left.is_complex
    else:
        left, right, complex_needed = _align_descriptors(
            mapping, initial_guess, extend_left=True, extend_right=True
        )

    if complex_needed:
        result = [
            left.descriptor.complex_zero(order=left.descriptor.order) for _ in range(left.num_vars)
        ]
        protected_func = lib.madng_ctpsa_protected_map_pair_call
        func = lib.mad_ctpsa_logpb
    else:
        result = [left.descriptor.zero(order=left.descriptor.order) for _ in range(left.num_vars)]
        protected_func = lib.madng_tpsa_protected_map_pair_call
        func = lib.mad_tpsa_logpb
    status = protected_func(
        func,
        left.num_vars,
        left.pointer_array,
        ffi.NULL if right is None else right.pointer_array,
        ffi.new('void*[]', [t.ptr for t in result]),
    )
    if status:
        left.flat[0]._raise_mad_error()
    field = TpsaVectorField(result, copy=False)
    if validate:
        # Compare against `left`, not mapping: a supplied initial guess can
        # trigger descriptor alignment or real-to-complex promotion.
        reconstructed = lie_exp(field)
        for name, expected_series, actual_series in zip(
            left.component_names, left.flat, reconstructed.flat, strict=True
        ):
            if not expected_series.is_close(actual_series, atol=atol, rtol=rtol):
                raise ValueError(
                    'Native lie_log_field did not reconstruct the input map: '
                    f'coordinate {name}. The logarithm may not have converged '
                    'or the map may lie outside the represented TPSA order.'
                )
    return field


def lie_log_generator(
    mapping: TpsaMap,
    initial_guess: TpsaVectorField[Tpsa] | TpsaVectorField[ComplexTpsa] | None = None,
    *,
    validate: bool = True,
    atol: float = 1e-12,
    rtol: float = 1e-10,
    pair_factors: Sequence[float | complex] | None = None,
    extend_order: bool = False,
) -> Tpsa | ComplexTpsa:
    """Return the scalar logarithmic generator using MAD-NG's sign.

    Use the same ``pair_factors`` as in ``lie_exp`` to recover f
    (up to a phase-space-independent integration constant).
    Set ``extend_order=True`` to allow the extra Hamiltonian order.

    When ``validate=True``, reject non-Hamiltonian logarithmic fields or
    generators not reconstructable at the requested order.
    """
    field = lie_log_field(mapping, initial_guess, validate=validate, atol=atol, rtol=rtol)
    return field.to_generator(
        validate=validate,
        atol=atol,
        rtol=rtol,
        pair_factors=pair_factors,
        extend_order=extend_order,
    )
