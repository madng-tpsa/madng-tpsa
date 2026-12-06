"""Shared, point-major numerical evaluation of scalar and tensor TPSAs."""

from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING, cast
from warnings import warn

import numpy as np

from ._cffi import ffi, lib
from ._tpsa_base import _TpsaBase
from .complex_tpsa import ComplexTpsa
from .tpsa import Tpsa

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from ._typing import Nested, Scalar
    from .tensor import TpsaTensor


def _values(values: Nested[Scalar] | None, count: int, group: str) -> np.ndarray:
    if values is None:
        return np.zeros(count)
    array = np.asarray(cast('ArrayLike', values))
    if array.ndim == 0:
        err_mess = f'Expected {count} {group} values along the last axis, got a scalar'
        raise ValueError(err_mess)
    if array.shape[-1] != count:
        err_mess = f'Expected {count} {group} values, got {array.shape[-1]}'
        raise ValueError(err_mess)
    # Preserve the old support for objects convertible to a numerical scalar.
    if array.dtype.kind not in 'biufc':
        array = array.astype(np.complex128)
    return array


def _has_imaginary(array: np.ndarray) -> bool:
    return bool(np.iscomplexobj(array) and np.any(array.imag != 0))


def evaluate(
    owner: _TpsaBase | TpsaTensor,
    var_values: Nested[Scalar] | None,
    param_values: Nested[Scalar] | None,
) -> np.ndarray:
    """Evaluate into a new NumPy buffer using the existing MAD-NG routines."""
    from .tensor import TpsaTensor

    nv, np_ = owner.descriptor.num_vars, owner.descriptor.num_params
    if nv <= 0:
        err_mess = 'Evaluation requires at least one descriptor variable'
        raise ValueError(err_mess)
    variables = _values(var_values, nv, 'variable')
    parameters = _values(param_values, np_, 'parameter')
    batch_shape = np.broadcast_shapes(variables.shape[:-1], parameters.shape[:-1])
    is_complex = (
        owner.is_complex if isinstance(owner, TpsaTensor) else isinstance(owner, ComplexTpsa)
    )

    if not is_complex and (_has_imaginary(variables) or _has_imaginary(parameters)):
        if isinstance(owner, TpsaTensor):
            warn_mess = (
                'Assigning complex values to a real TpsaTensor. '
                'Used a temporary complex tensor for evaluation.'
            )
            owner = owner.to_complex()
        elif isinstance(owner, Tpsa):
            warn_mess = (
                'Assigning complex values to a real Tpsa. '
                'Used a temporary complex TPSA for evaluation.'
            )
            owner = ComplexTpsa.from_tpsa(owner)
        else:
            err_mess = 'Unsupported real TPSA type'
            raise TypeError(err_mess)
        warn(warn_mess, UserWarning, stacklevel=3)
        is_complex = True

    if isinstance(owner, TpsaTensor):
        shape, size = owner.shape, owner.size
    else:
        shape, size = (), 1
    dtype = np.complex128 if is_complex else np.float64
    result = np.empty(batch_shape + shape, dtype=dtype)
    npoints = prod(batch_shape)
    if npoints == 0 or size == 0:
        return result

    # Broadcasting, casting, and packing occur in NumPy, not Python loops.
    # Allocate aligned, contiguous, native-endian buffers for CFFI.
    points = np.empty(batch_shape + (nv + np_,), dtype=dtype)
    points[..., :nv] = variables if is_complex else variables.real
    points[..., nv:] = parameters if is_complex else parameters.real
    if isinstance(owner, TpsaTensor):
        pointers = owner.pointer_array
    else:
        pointers = ffi.new('void*[]', [owner.ptr])

    # Keep both from_buffer objects alive until all calls have returned. Using
    # a byte buffer also works with CFFI's ABI-mode complex pointer types.
    input_buffer = ffi.from_buffer('char[]', points)
    output_buffer = ffi.from_buffer('char[]', result)
    ctype = 'double _Complex*' if is_complex else 'double*'
    inputs = ffi.cast(ctype, input_buffer)
    outputs = ffi.cast(ctype, output_buffer)
    nb = nv + np_
    if is_complex:
        protected_eval = lib.madng_ctpsa_protected_map_eval_call
        native_eval = lib.mad_ctpsa_eval
    else:
        protected_eval = lib.madng_tpsa_protected_map_eval_call
        native_eval = lib.mad_tpsa_eval

    # MAD-NG accepts at most nv output components per call. Reuse each
    # component block for all points; only pointer offsets change per point.
    for start in range(0, size, nv):
        count = min(nv, size - start)
        block = pointers + start
        for i in range(npoints):
            status = protected_eval(
                native_eval, count, block, nb, inputs + i * nb, outputs + i * size + start
            )
            if status:
                _TpsaBase._raise_mad_error()
    return result
