"""Shared implementation for real and complex TPSA objects."""

from __future__ import annotations

from typing import TYPE_CHECKING, Generic, Literal, TypeVar, cast, overload

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from typing import Any, Self

    from numpy.typing import DTypeLike

    from ._typing import BasisTransformation, DerivativeDirection, Nested, Scalar, SubstitutionGroup
    from .complex_tpsa import ComplexTpsa
    from .formatting import FormatStringStyle, FormatStyle, LatexExpression, PrintableTable
    from .tpsa import Tpsa

import json
import operator
from abc import ABC, abstractmethod
from numbers import Integral
from pathlib import Path

import numpy as np
import scipy.special

from ._cffi import ffi, lib
from ._json import TpsaJSONDecoder, TpsaJSONEncoder
from .descriptor import Descriptor
from .errors import TpsaError
from .formatting import format_polynomial

_Coefficient = TypeVar('_Coefficient')
_InputCoefficient = TypeVar('_InputCoefficient')


def _match_labels(
    old_labels: Sequence[str],
    new_labels: Sequence[str],
    rename: Mapping[str, str] | None = None,
    *,
    offset: int = 0,
) -> list[int | None]:
    """Map old indices to new indices, or None if absent.

    With no renaming and no missing labels, this reduces to
    `old_labels == [new_labels[i - offset] for i in res]`.
    """
    rename = dict(rename or {})
    if len(set(old_labels)) != len(old_labels):
        err_mess = 'Old labels are not unique'
        raise ValueError(err_mess)
    if len(set(new_labels)) != len(new_labels):
        err_mess = 'New labels are not unique'
        raise ValueError(err_mess)

    unknown = rename.keys() - set(old_labels)
    if unknown:
        err_mess = f'Unknown source labels: {unknown}'
        raise ValueError(err_mess)

    lookup = {name: i + offset for i, name in enumerate(new_labels)}
    for target in rename.values():
        if target not in lookup:
            err_mess = f'Unknown target label: {target}'
            raise ValueError(err_mess)

    positions = [lookup.get(rename.get(name, name)) for name in old_labels]
    present = [p for p in positions if p is not None]
    if len(set(present)) != len(present):
        err_mess = 'Multiple labels map to the same target'
        raise ValueError(err_mess)

    return positions


class _TpsaBase(ABC, Generic[_Coefficient, _InputCoefficient]):
    """Common functionality for wrappers around MAD-NG TPSA objects."""

    __slots__ = ()

    _UFUNC_DISPATCH = {
        np.sqrt: operator.methodcaller('sqrt'),
        np.exp: operator.methodcaller('exp'),
        np.log: operator.methodcaller('log'),
        np.sin: operator.methodcaller('sin'),
        np.cos: operator.methodcaller('cos'),
        np.tan: operator.methodcaller('tan'),
        np.sinh: operator.methodcaller('sinh'),
        np.cosh: operator.methodcaller('cosh'),
        np.tanh: operator.methodcaller('tanh'),
        np.arcsin: operator.methodcaller('asin'),
        np.arccos: operator.methodcaller('acos'),
        np.arctan: operator.methodcaller('atan'),
        np.arcsinh: operator.methodcaller('asinh'),
        np.arccosh: operator.methodcaller('acosh'),
        np.arctanh: operator.methodcaller('atanh'),
        np.negative: operator.neg,
        np.positive: operator.pos,
        np.add: operator.add,
        np.subtract: operator.sub,
        np.multiply: operator.mul,
        np.divide: operator.truediv,
        np.power: operator.pow,
        scipy.special.erf: operator.methodcaller('erf'),
        scipy.special.erfc: operator.methodcaller('erfc'),
        scipy.special.erfcx: operator.methodcaller('erfcx'),
        scipy.special.erfi: operator.methodcaller('erfi'),
        scipy.special.wofz: operator.methodcaller('wofz'),
    }

    @abstractmethod
    def __init__(self, descriptor: Descriptor, truncation_order: int | None = None) -> None:
        """Initialize the TPSA object with a descriptor and an optional truncation order."""

    @classmethod
    @abstractmethod
    def from_ptr(
        cls, ptr: Any, descriptor: Descriptor | None = None, *, become_owner: bool = False
    ) -> Tpsa | ComplexTpsa:
        """Retrieve an existing TPSA or adopt an unwrapped native allocation."""

    def to_dict(
        self, *, store_descriptor: bool = True, tol: float = 0.0
    ) -> dict[str | tuple[int, ...], Any]:
        """Return a dictionary representation of the TPSA series."""
        dct: dict[str | tuple[int, ...], Any] = {'__class__': self.__class__.__name__}
        if store_descriptor:
            dct['descriptor'] = self.descriptor.to_dict()
        dct['truncation_order'] = self.truncation_order
        for mon, coeff in self.monomial_coeffs(tol=tol).items():
            dct[mon] = coeff
        return dct

    @classmethod
    def from_dict(
        cls, dct: dict[str | tuple[int, ...], Any], descriptor: Descriptor | None = None
    ) -> Self:
        """Instantiate a Tpsa from a dictionary representation."""
        dct = dct.copy()
        class_name = dct.pop('__class__', None)
        if cls.__name__ != class_name:
            err_mess = f'Wrong dict: expected class {cls.__name__}, got {class_name}'
            raise ValueError(err_mess)
        desc_dict = dct.pop('descriptor', None)
        if desc_dict is not None:
            desc_from_dict = Descriptor.from_dict(desc_dict)
            if descriptor is None:
                descriptor = desc_from_dict
            elif desc_from_dict is not descriptor:
                err_mess = 'Provided Descriptor does not agree with descriptor in dict.'
                raise ValueError(err_mess)
        elif descriptor is None:
            err_mess = (
                'Descriptor is missing in the dictionary. Please provide it '
                "explicitly with the argument 'Descriptor'."
            )
            raise ValueError(err_mess)
        truncation_order = dct.pop('truncation_order', None)
        if truncation_order is None:
            err_mess = 'Truncation order is missing in the dictionary'
            raise ValueError(err_mess)
        instance = cls(descriptor=descriptor, truncation_order=truncation_order)
        instance.update(dct)
        return instance

    def to_json(
        self, *, file: str | Path | None = None, store_descriptor: bool = True, tol: float = 0.0
    ) -> str:
        """Store to a JSON file if specified. Return a JSON string representation of the TPSA."""
        dct = self.to_dict(store_descriptor=store_descriptor, tol=tol)
        if file is not None:
            with Path(file).open('w') as fp:
                json.dump(dct, fp, cls=TpsaJSONEncoder)
        return json.dumps(dct, cls=TpsaJSONEncoder)

    @classmethod
    def from_json(cls, file: str | Path, descriptor: Descriptor | None = None) -> Self:
        """Load a TPSA series from a JSON file or string."""
        try:
            with Path(file).open('r') as fp:
                dct = json.load(fp, cls=TpsaJSONDecoder)
        except (OSError, FileNotFoundError) as e:
            if isinstance(file, Path):
                raise e
            dct = json.loads(file, cls=TpsaJSONDecoder)
        return cls.from_dict(dct=dct, descriptor=descriptor)

    def evaluate(
        self,
        var_values: Nested[Scalar] | None = None,
        param_values: Nested[Scalar] | None = None,
    ) -> float | complex | np.ndarray:
        """Evaluate the stored polynomial at one or more numerical points.

        The last axis of each input contains its descriptor variables or
        parameters, in descriptor order. Leading axes are broadcast together.
        An omitted group is evaluated at zero. For one point, return a Python
        float or complex; for a batch, return an array with the broadcast shape.
        Complex inputs promote a real series temporarily, with a warning.
        Neither evaluation nor promotion changes the original series.

        Examples
        --------
        >>> d = Descriptor(('x',), order=4, param_names=('k',), param_order=2)
        >>> x = d.var('x')
        >>> k = d.param('k')
        >>> f = x**2 + k * x
        >>> f.evaluate([2], [3])
        10.0
        >>> f.evaluate([[1], [2], [3]], [3])
        array([ 4., 10., 18.])
        """
        from ._evaluation import evaluate

        result = evaluate(self, var_values, param_values)
        return result.item() if result.ndim == 0 else result

    def substitute(
        self,
        var_subs: SubstitutionGroup | None = None,
        param_subs: SubstitutionGroup | None = None,
        /,
        *,
        full_order: bool = False,
        **substitutions: Scalar | Tpsa | ComplexTpsa,
    ) -> Tpsa | ComplexTpsa:
        """Simultaneously substitute variables and parameters in this scalar."""
        from .tensor import TpsaTensor

        return (
            TpsaTensor([self], copy=False)
            .substitute(var_subs, param_subs, full_order=full_order, **substitutions)
            .flat[0]
        )

    def change_basis(
        self,
        transformations: Mapping[str, BasisTransformation],
        *,
        names: Mapping[str, str] | None = None,
        full_order: bool = False,
    ) -> Tpsa | ComplexTpsa:
        """Re-express this series in new coordinates, with independent storage.

        See :meth:`TpsaTensor.change_basis` for callable conventions, descriptor
        inference and truncation rules.

        Examples
        --------
        >>> t = Descriptor(('x',), order=4).var('x')
        >>> new_t = t.change_basis({'x': lambda u: u + u**2})
        """
        from .tensor import TpsaTensor

        return (
            TpsaTensor([self])
            .change_basis(transformations, names=names, full_order=full_order)
            .flat[0]
        )

    def change_descriptor(
        self,
        descriptor: Descriptor,
        *,
        var_name_map: Mapping[str, str] | None = None,
        param_name_map: Mapping[str, str] | None = None,
        truncate: bool = False,
        truncation_order: int | None = None,
    ) -> Self:
        """Convert this TPSA to a different descriptor.

        If a monomial exceeds a destination order limit, it is discarded
        if truncate=True; otherwise an error is raised. If a variable or
        parameter is absent from the destination descriptor and the
        polynomial depends on it, conversion raises a ValueError, even
        when truncate=True. By default the allocation order is preserved
        (bounded by the target descriptor); truncation_order explicitly
        selects the new allocation order. Expanding it does not recover
        coefficients discarded by previous truncations.
        """
        old = self.descriptor
        target_order = (
            min(self.truncation_order, descriptor.order)
            if truncation_order is None
            else self._validate_degree(truncation_order, descriptor.order)
        )
        if (
            descriptor is old
            and not var_name_map
            and not param_name_map
            and target_order == self.truncation_order
        ):
            return self.copy()

        positions = [
            *_match_labels(old.var_names, descriptor.var_names, var_name_map),
            *_match_labels(
                old.param_names, descriptor.param_names, param_name_map, offset=descriptor.num_vars
            ),
        ]

        result = type(self)(descriptor, truncation_order=target_order)

        # Native convert silently drops unrepresentable terms. Only take this
        # path if loss is explicitly allowed or impossible by the order caps.
        # Never pass a negative index: upstream convert currently has an
        # unsafe indexing path when a removed variable has zero exponent.
        if all(target is not None for target in positions):
            degree = self.degree
            caps = descriptor.max_orders
            lossless = (
                degree <= target_order
                and min(old.param_order, degree) <= descriptor.param_order
                and all(
                    min(cap, degree) <= caps[target]  # ty: ignore
                    for cap, target in zip(old.max_orders, positions, strict=True)
                )
            )
            if truncate or lossless:
                prefix, _, _ = self._native_array_spec()
                indices = ffi.new('int[]', positions)
                getattr(lib, prefix + '_convert')(self.ptr, result.ptr, len(positions), indices, 0)
                return result

        for monomial, coefficient in self.monomial_coeffs(tol=0).items():
            exponents = [0] * descriptor.monomial_length
            for power, target in zip(monomial, positions, strict=True):
                if target is not None:
                    exponents[target] = power
                elif power:
                    err_mess = 'Cannot remove a variable or parameter on which the TPSA depends'
                    raise ValueError(err_mess)

            # Check allocated order and all descriptor restrictions.
            if sum(exponents) > target_order or not descriptor.is_valid_monomial(exponents):
                if truncate:
                    continue
                err_mess = f'New descriptor cannot represent {tuple(exponents)}'
                raise ValueError(err_mess)
            result.set(exponents, cast('_InputCoefficient', coefficient))

        return result

    def _native_array_spec(self):
        from .complex_tpsa import ComplexTpsa

        if isinstance(self, ComplexTpsa):
            return 'mad_ctpsa', 'double _Complex[]', np.complex128
        return 'mad_tpsa', 'double[]', np.float64

    def _prepare_assignment(self, value, *, truncate=False):
        """Validate/convert a source without modifying the destination."""
        from .complex_tpsa import ComplexTpsa
        from .tpsa import Tpsa

        if value is self:
            return self
        if not isinstance(value, _TpsaBase):
            return self._coerce_coefficients(value).item()
        if isinstance(self, Tpsa) and isinstance(value, ComplexTpsa):
            if not value.imag().is_zero():
                message = 'Cannot assign complex coefficients to a real TPSA'
                raise TypeError(message)
            value = value.real()
        elif isinstance(self, ComplexTpsa) and isinstance(value, Tpsa):
            value = ComplexTpsa.from_tpsa(value)
        if value.descriptor is not self.descriptor or (
            not truncate and value.degree > self.truncation_order
        ):
            value = value.change_descriptor(
                self.descriptor,
                truncate=truncate,
                truncation_order=self.truncation_order,
            )
        return value

    def _assign_prepared(self, value):
        if value is self:
            return
        prefix, _, _ = self._native_array_spec()
        if isinstance(value, _TpsaBase):
            getattr(lib, prefix + '_copy')(value.ptr, self.ptr)
        elif prefix == 'mad_tpsa':
            lib.mad_tpsa_setval(self.ptr, value)
        else:
            lib.mad_ctpsa_setval_r(self.ptr, value.real, value.imag)

    def copy_from(self, value, *, truncate=False) -> None:
        """Assign a polynomial or constant without changing this allocation.

        Match descriptor labels, never silently discard non-zero monomials
        unless truncate=True, and preserve the destination coefficient type
        and allocated order. A scalar replaces the whole polynomial.
        """
        self._assign_prepared(self._prepare_assignment(value, truncate=truncate))

    def _coerce_coefficients(self, values):
        _, _, dtype = self._native_array_spec()
        values = np.asarray(values)
        if dtype == np.float64 and values.dtype.kind == 'O':
            from ._scalar import as_real_scalar

            return np.asarray([as_real_scalar(v) for v in values.flat], dtype=dtype).reshape(
                values.shape
            )
        if dtype == np.float64 and np.iscomplexobj(values):
            if np.any(values.imag != 0):
                message = 'Cannot assign complex coefficients to a real TPSA'
                raise TypeError(message)
            values = values.real
        return np.asarray(values, dtype=dtype)

    def _normalise_coefficient_indices(self, indices):
        prefix, _, _ = self._native_array_spec()
        size = getattr(lib, prefix + '_len')(self.ptr, False)  # noqa: FBT003
        if isinstance(indices, slice):
            indices = np.arange(*indices.indices(size), dtype=np.intp)
        indices = np.asarray(indices)
        if indices.dtype.kind not in 'iu':
            message = 'Coefficient indices must be integers'
            raise TypeError(message)
        if np.any(indices < 0) or np.any(indices >= size):
            message = 'Coefficient index exceeds TPSA truncation order'
            raise IndexError(message)
        return indices.astype(np.intp, copy=False)

    @staticmethod
    def _coefficient_runs(indices):
        """Yield contiguous runs in the supplied order (duplicates retained)."""
        if len(indices):
            start = 0
            for end in range(1, len(indices)):
                if indices[end] != indices[end - 1] + 1:
                    yield start, end
                    start = end
            yield start, len(indices)

    def get_coefficients_by_index(self, indices, *, method='auto'):
        """Read native indices; auto groups contiguous runs, scalar forces singles.

        method='block' requires one consecutive ascending block. Indices may
        be an integer, array or slice. Returned numerical data are independent.
        """
        indices = self._normalise_coefficient_indices(indices)
        prefix, ctype, dtype = self._native_array_spec()
        flat = indices.ravel()
        inverse = None
        if method == 'auto' and flat.size > 1 and np.any(np.diff(flat) <= 0):
            flat, inverse = np.unique(flat, return_inverse=True)
        values = np.empty(flat.size, dtype=dtype)
        runs = self._coefficient_runs(flat)
        if method == 'scalar':
            runs = ((i, i + 1) for i in range(len(flat)))
        elif method == 'block':
            if np.any(np.diff(flat) != 1):
                message = 'Block method requires consecutive indices'
                raise ValueError(message)
            runs = ((0, len(flat)),) if len(flat) else ()
        elif method != 'auto':
            message = 'Expected method auto, scalar or block'
            raise ValueError(message)
        for lo, hi in runs:
            if hi - lo == 1 and method != 'block':
                if prefix == 'mad_tpsa':
                    values[lo] = lib.mad_tpsa_geti(self.ptr, int(flat[lo]))
                else:
                    coefficient = ffi.new('double _Complex*')
                    lib.mad_ctpsa_geti_r(self.ptr, int(flat[lo]), coefficient)
                    values[lo] = complex(coefficient[0])
            else:
                getattr(lib, prefix + '_getv')(
                    self.ptr, int(flat[lo]), hi - lo, ffi.from_buffer(ctype, values[lo:hi])
                )
        if inverse is not None:
            values = values[inverse]
        return values.item() if indices.ndim == 0 else values.reshape(indices.shape)

    def _prepare_coefficient_write(self, indices, values, method):
        indices = self._normalise_coefficient_indices(indices)
        values = np.broadcast_to(self._coerce_coefficients(values), indices.shape)
        if method not in ('auto', 'scalar', 'block'):
            message = 'Expected method auto, scalar or block'
            raise ValueError(message)
        if method == 'block' and np.any(np.diff(indices.ravel()) != 1):
            message = 'Block method requires consecutive indices'
            raise ValueError(message)
        indices = indices.ravel()
        values = np.ascontiguousarray(values).ravel()
        if method == 'auto' and indices.size > 1 and np.any(np.diff(indices) <= 0):
            # Sort unique native indices, keeping each last supplied value.
            unique, reverse_positions = np.unique(indices[::-1], return_index=True)
            values = values[indices.size - 1 - reverse_positions]
            indices = unique
        return indices, values

    def _write_coefficient_indices(self, indices, values, method):
        prefix, ctype, _ = self._native_array_spec()
        runs = self._coefficient_runs(indices)
        if method == 'scalar':
            runs = ((i, i + 1) for i in range(len(indices)))
        elif method == 'block':
            runs = ((0, len(indices)),) if len(indices) else ()
        used_block = False
        for lo, hi in runs:
            if hi - lo == 1 and method != 'block':
                idx, value = int(indices[lo]), values[lo].item()
                if prefix == 'mad_tpsa':
                    lib.mad_tpsa_seti(self.ptr, idx, 0.0, value)
                else:
                    lib.mad_ctpsa_seti_r(self.ptr, idx, 0.0, 0.0, value.real, value.imag)
            else:
                getattr(lib, prefix + '_setv')(
                    self.ptr, int(indices[lo]), hi - lo, ffi.from_buffer(ctype, values[lo:hi])
                )
                used_block = True
        if used_block:
            getattr(lib, prefix + '_update')(self.ptr)

    def set_coefficients_by_index(self, indices, values, *, method='auto') -> None:
        """Set native coefficient indices in place; unselected terms are unchanged."""
        indices, values = self._prepare_coefficient_write(indices, values, method)
        self._write_coefficient_indices(indices, values, method)

    def get_coefficients(self, monomials, *, method='auto'):
        """Read one exponent vector or a batch of monomials."""
        return self.get_coefficients_by_index(
            self.descriptor.monomial_index(monomials), method=method
        )

    def set_coefficients(self, monomials, values, *, method='auto') -> None:
        """Set one exponent vector or a batch of monomials in place."""
        self.set_coefficients_by_index(
            self.descriptor.monomial_index(monomials), values, method=method
        )

    set_coefficient = set_coefficients

    def _read_linear_block(self, start: int, values: np.ndarray) -> None:
        """Read a known contiguous first-order block into a numerical buffer."""
        if values.size:
            prefix, ctype, _ = self._native_array_spec()
            getattr(lib, prefix + '_getv')(
                self.ptr, start, values.size, ffi.from_buffer(ctype, values)
            )

    def _validate_linear_write(self, count: int) -> None:
        # All descriptor variables and parameters have a positive order cap.
        # setv silently discards coefficients above the allocation order.
        if count and self.truncation_order < 1:
            message = 'Coefficient index exceeds TPSA truncation order'
            raise IndexError(message)

    def _write_linear_block(self, start: int, values: np.ndarray) -> None:
        """Write a prevalidated, contiguous block and update native degree bounds."""
        if values.size:
            prefix, ctype, _ = self._native_array_spec()
            getattr(lib, prefix + '_setv')(
                self.ptr, start, values.size, ffi.from_buffer(ctype, values)
            )
            getattr(lib, prefix + '_update')(self.ptr)

    def _get_linear_coefficients(self, start: int, count: int) -> np.ndarray:
        _, _, dtype = self._native_array_spec()
        values = np.empty(count, dtype=dtype)
        self._read_linear_block(start, values)
        return values

    def _set_linear_coefficients(self, start: int, count: int, values) -> None:
        values = np.ascontiguousarray(np.broadcast_to(self._coerce_coefficients(values), (count,)))
        self._validate_linear_write(count)
        self._write_linear_block(start, values)

    @property
    def linear_coefficients(self) -> np.ndarray:
        """First-order variable coefficients as an independent numerical array."""
        return self._get_linear_coefficients(1, self.descriptor.num_vars)

    @linear_coefficients.setter
    def linear_coefficients(self, values) -> None:
        self._set_linear_coefficients(1, self.descriptor.num_vars, values)

    @property
    def linear_param_coefficients(self) -> np.ndarray:
        """First-order parameter coefficients as an independent numerical array."""
        start = 1 + self.descriptor.num_vars
        return self._get_linear_coefficients(start, self.descriptor.num_params)

    @linear_param_coefficients.setter
    def linear_param_coefficients(self, values) -> None:
        start = 1 + self.descriptor.num_vars
        self._set_linear_coefficients(start, self.descriptor.num_params, values)

    def _inplace(self, other, op):
        """Preserve the allocation and reject lossy descriptor adaptation."""
        from .tpsa import Tpsa

        if not isinstance(other, _TpsaBase):
            integer_power = op == 'pow' and isinstance(other, (int, np.integer))
            other = self._coerce_coefficients(other).item()
            if integer_power:
                other = int(other.real if isinstance(other, complex) else other)
            if op in ('add', 'sub'):
                increment = other if op == 'add' else -other
                if isinstance(self, Tpsa):
                    lib.mad_tpsa_seti(self.ptr, 0, 1.0, increment)
                else:
                    lib.mad_ctpsa_seti_r(self.ptr, 0, 1.0, 0.0, increment.real, increment.imag)
                return self
            if op in ('mul', 'div'):
                if op == 'div' and other == 0:
                    message = 'Division by zero scalar'
                    raise ZeroDivisionError(message)
                if isinstance(self, Tpsa):
                    fn = lib.mad_tpsa_scl if op == 'mul' else lib.mad_tpsa_divn
                    fn(self.ptr, other, self.ptr)
                else:
                    fn = lib.mad_ctpsa_scl_r if op == 'mul' else lib.mad_ctpsa_divn_r
                    fn(self.ptr, other.real, other.imag, self.ptr)
                return self
        else:
            other = self._prepare_assignment(other)
            if op in ('add', 'sub'):
                sign = 1.0 if op == 'add' else -1.0
                if isinstance(self, Tpsa):
                    lib.mad_tpsa_acc(other.ptr, sign, self.ptr)
                else:
                    lib.mad_ctpsa_acc_r(other.ptr, sign, 0.0, self.ptr)
                return self
            # The full descriptor algebra defines truncation for nonlinear
            # arithmetic. For a smaller allocation, compute first and reject
            # if the full result cannot be represented in that allocation.
            if self.truncation_order == self.descriptor.order:
                prefix, _, _ = self._native_array_spec()
                fn = ffi.addressof(lib, prefix + '_' + op)
                status = lib.madng_tpsa_protected_binary_call(fn, self.ptr, other.ptr, self.ptr)
                if status:
                    self._raise_mad_error()
                return self
        # Power by a scalar and nonlinear arithmetic with reduced order:
        # use the existing protected/out-of-place implementation, then
        # perform a checked copy. No replacement of the owning pointer.
        result = getattr(self, '__' + ('truediv' if op == 'div' else op) + '__')(other)
        self.copy_from(result)
        return self

    def __iadd__(self, other):
        return self._inplace(other, 'add')

    def __isub__(self, other):
        return self._inplace(other, 'sub')

    def __imul__(self, other):
        return self._inplace(other, 'mul')

    def __itruediv__(self, other):
        return self._inplace(other, 'div')

    def __ipow__(self, other):
        from .map import TpsaMap

        if isinstance(other, TpsaMap):
            return NotImplemented
        return self._inplace(other, 'pow')

    def _coefficient_array(self) -> np.ndarray:
        """Return an independent dense array in native coefficient-index order."""
        prefix, ctype, dtype = self._native_array_spec()
        size = getattr(lib, prefix + '_len')(self.ptr, True)  # noqa: FBT003
        values = np.empty(size, dtype=dtype)
        getattr(lib, prefix + '_getv')(self.ptr, 0, size, ffi.from_buffer(ctype, values))
        return values

    def _with_coefficients(self, values: np.ndarray) -> Self:
        """Build a fresh series from a native coefficient-array prefix."""
        prefix, ctype, dtype = self._native_array_spec()
        result = type(self)(self.descriptor, truncation_order=self.truncation_order)
        values = np.ascontiguousarray(values, dtype=dtype)
        getattr(lib, prefix + '_setv')(result.ptr, 0, values.size, ffi.from_buffer(ctype, values))
        getattr(lib, prefix + '_update')(result.ptr)
        return result

    def is_close(self, other: _TpsaBase, *, atol: float = 1e-12, rtol: float = 1e-10) -> bool:
        """Compare all coefficients on the same descriptor; missing orders are zero.

        The relative tolerance is measured against other, as in numpy.isclose.
        Non-finite coefficients never compare equal.
        """
        if not np.isfinite(atol) or not np.isfinite(rtol) or atol < 0 or rtol < 0:
            err_mess = 'Comparison tolerances must be finite and non-negative'
            raise ValueError(err_mess)
        if not isinstance(other, _TpsaBase) or other.descriptor is not self.descriptor:
            return False
        a, b = self._coefficient_array(), other._coefficient_array()
        if a.size < b.size:
            a = np.pad(a, (0, b.size - a.size))
        elif b.size < a.size:
            b = np.pad(b, (0, a.size - b.size))
        return bool(
            np.all(np.isfinite(a))
            and np.all(np.isfinite(b))
            and np.allclose(a, b, atol=atol, rtol=rtol)
        )

    def _homogeneous_grouped(self, degree: int, wrt: str | tuple[str, ...]) -> Self:
        degree = self._validate_degree(degree, self.truncation_order)
        values = self._coefficient_array()
        if isinstance(wrt, tuple):
            degrees = self.descriptor._subset_degree_table(values.size, wrt)
        elif wrt in ('vars', 'params'):
            degrees = self.descriptor._degree_table(values.size)[0 if wrt == 'vars' else 1]
        else:
            err_mess = "wrt must be 'all', 'vars', 'params', or a tuple of argument names"
            raise ValueError(err_mess)
        values[degrees != degree] = 0
        return self._with_coefficients(values)

    @property
    @abstractmethod
    def ptr(self) -> Any:
        """Low-level TPSA pointer."""

    @property
    @abstractmethod
    def descriptor(self) -> Descriptor:
        """Descriptor that defines the TPSA space."""

    @property
    @abstractmethod
    def truncation_order(self) -> int:
        """Maximum order stored by this series."""

    @property
    @abstractmethod
    def degree(self) -> int:
        """Highest order currently containing a non-zero coefficient."""

    @property
    @abstractmethod
    def const_part(self) -> _Coefficient:
        """Return the constant coefficient."""

    @const_part.setter
    @abstractmethod
    def const_part(self, value: _InputCoefficient) -> None:
        """Return the constant coefficient."""

    @abstractmethod
    def homogeneous(self, degree: int, *, wrt: str | tuple[str, ...] = 'all') -> Self:
        """Return the homogeneous part of the requested degree."""

    @abstractmethod
    def truncate(self, degree: int) -> Self:
        """Return a truncated copy through the requested degree."""

    @abstractmethod
    def clear_order(self, degree: int) -> Self:
        """Return a copy without coefficients of the requested degree."""

    @abstractmethod
    def get(self, monomial: Iterable[int]) -> _Coefficient:
        """Return a monomial coefficient."""

    @abstractmethod
    def set(self, monomial: Iterable[int], value: _InputCoefficient) -> None:
        """Set a monomial coefficient."""

    @abstractmethod
    def copy(self) -> Self:
        """Return an independent native allocation with the same coefficients."""

    def __copy__(self) -> Self:
        """Copy the native TPSA, never just the owning Python wrapper."""
        return self.copy()

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        """Copy the native TPSA while retaining its shared descriptor."""
        result = self.copy()
        memo[id(self)] = result
        return result

    @abstractmethod
    def _derivative_from_orders(self, orders: tuple[int, ...]) -> Self:
        """Differentiate using an already validated exponent vector."""

    def __getitem__(self, monomial: Iterable[int]) -> _Coefficient:
        return self.get(monomial)

    def __setitem__(self, monomial: Iterable[int], value: _InputCoefficient) -> None:
        self.set(monomial, value)

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        """Map supported NumPy ufunc calls to the matching TPSA operations."""
        if method != '__call__' or kwargs:
            return NotImplemented

        # NumPy scalar operators re-enter ufunc dispatch, so unpack them for Python dispatch.
        inputs = tuple(value.item() if isinstance(value, np.generic) else value for value in inputs)

        dispatcher = self._UFUNC_DISPATCH.get(ufunc)
        if dispatcher is None:
            return NotImplemented
        return dispatcher(*inputs)

    @abstractmethod
    def clear(self) -> None:
        """Set all coefficients to zero in place."""

    @abstractmethod
    def monomial_coeffs(self, tol: float = 1e-14) -> dict[tuple[int, ...], _Coefficient]:
        """Return stored monomial coefficients."""

    @abstractmethod
    def grad(self) -> list[_Coefficient]:
        """Return first-order coefficients for the descriptor variables."""

    @abstractmethod
    def param_grad(self) -> list[_Coefficient]:
        """Return first-order coefficients for descriptor parameters."""

    @staticmethod
    def _raise_mad_error() -> None:
        location = ffi.string(lib.madng_tpsa_last_error_location()).decode()
        message = ffi.string(lib.madng_tpsa_last_error_message()).decode()
        if location:
            raise TpsaError(f'GTPSA error in {location}: {message}')
        raise TpsaError(f'GTPSA error: {message}')

    @staticmethod
    def _validate_degree(degree: object, max_order: int) -> int:
        if not isinstance(degree, Integral) or isinstance(degree, bool):
            message = 'degree must be an integer'
            raise TypeError(message)
        degree = int(degree)
        if not 0 <= degree <= max_order:
            message = f'degree must satisfy 0 <= degree <= {max_order}'
            raise ValueError(message)
        return degree

    def coefficient(self, monomials):
        """Return one coefficient or a numerical array of coefficients."""
        return self.get_coefficients(monomials)

    def update(self, coeff_dict):
        """Update a batch of monomial coefficients in place."""
        if coeff_dict:
            self.set_coefficients(list(coeff_dict), list(coeff_dict.values()))

    def _check_monomial(self, monomial: list[int]) -> None:
        """Raise if ``monomial`` is invalid for this descriptor or series order."""
        if len(monomial) != self.descriptor.monomial_length:
            raise ValueError(f'Monomial must have length {self.descriptor.monomial_length}')
        if sum(monomial) > self.truncation_order:
            message = f'Monomial degree exceeds TPSA order {self.truncation_order}'
            raise ValueError(message)
        if not self.descriptor.is_valid_monomial(monomial):
            message = 'Monomial is not valid for this descriptor'
            raise ValueError(message)

    def _integration_index(self, wrt: DerivativeDirection) -> int:
        """Resolve one variable direction for formal integration."""
        from ._derivatives import resolve_derivative_orders

        orders = resolve_derivative_orders(self.descriptor, wrt)
        if sum(orders) != 1:
            err_mess = 'Integration requires a single variable direction'
            raise ValueError(err_mess)
        index = orders.index(1) + 1
        if index > self.descriptor.num_vars:
            err_mess = 'MAD-NG does not support integration with respect to parameters'
            raise NotImplementedError(err_mess)
        return index

    def _compatible(self, other: _TpsaBase) -> bool:
        return self.descriptor is other.descriptor and bool(
            lib.madng_tpsa_check_tpsa_compatibility(self.ptr, other.ptr)
        )

    def _check_compatible(self, other: _TpsaBase) -> None:
        if not self._compatible(other):
            err_mess = 'TPSAs have incompatible descriptors or coordinate labels'
            raise ValueError(err_mess)

    def __array__(
        self,
        dtype: DTypeLike | None = None,
        copy: bool | None = None,  # noqa: FBT001
    ) -> np.ndarray:
        """Represent this TPSA as a scalar object in a NumPy array."""
        if dtype is not None and np.dtype(dtype) != np.dtype(object):
            err_mess = 'TPSAs require an object-dtype NumPy array'
            raise TypeError(err_mess)
        if copy is False:
            err_mess = 'Cannot provide a zero-copy NumPy representation'
            raise ValueError(err_mess)
        result = np.empty((), dtype=object)
        result[()] = self
        return result

    @overload
    def format(
        self,
        style: FormatStringStyle = 'unicode',
        *,
        max_terms: int | None = None,
        coeff_spec: str | None = None,
        force_momenta: tuple[str, ...] = (),
        tol: float | None = None,
    ) -> str: ...

    @overload
    def format(
        self,
        style: Literal['table'],
        *,
        max_terms: int | None = None,
        coeff_spec: str | None = None,
        force_momenta: tuple[str, ...] = (),
        tol: float | None = None,
    ) -> PrintableTable: ...

    @overload
    def format(
        self,
        style: Literal['math'],
        *,
        max_terms: int | None = None,
        coeff_spec: str | None = None,
        force_momenta: tuple[str, ...] = (),
        tol: float | None = None,
    ) -> LatexExpression: ...

    @overload
    def format(
        self,
        style: FormatStyle,
        *,
        max_terms: int | None = None,
        coeff_spec: str | None = None,
        force_momenta: tuple[str, ...] = (),
        tol: float | None = None,
    ) -> str | PrintableTable: ...

    def format(
        self,
        style: FormatStyle = 'unicode',
        *,
        max_terms: int | None = None,
        coeff_spec: str | None = None,
        force_momenta: tuple[str, ...] = (),
        tol: float | None = None,
    ) -> str | PrintableTable:
        """Format the TPSA as text, a Rich table, or LaTeX mathematics."""
        return format_polynomial(
            tpsa=self,
            style=style,
            max_terms=max_terms,
            coeff_spec=coeff_spec,
            force_momenta=force_momenta,
            tol=tol,
        )

    def __repr__(self) -> str:
        """Return a compact, human-readable polynomial representation."""
        name = type(self).__name__
        return f'<{name}({self.format(max_terms=3, tol=1e-16)})>'
