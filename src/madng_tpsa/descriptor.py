"""GTPSA descriptor objects.

A descriptor defines the algebraic space for TPSA series: its variables,
parameters, and their polynomial-order limits. Every ``Tpsa`` object is created
on a descriptor, and series can only be combined meaningfully when they belong
to compatible descriptors.

The Python object is a small handle to the underlying MAD-NG GTPSA descriptor.
MAD-NG interns equivalent native algebras. This module gives each distinct
Python label set its own Descriptor view of the shared native pointer, and
keeps the native allocation alive until the last labelled view is released.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, SupportsComplex, cast, overload

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Any, ClassVar, SupportsFloat

    from .complex_tpsa import ComplexTpsa
    from .tpsa import Tpsa

import warnings
from numbers import Integral
from weakref import WeakValueDictionary

import numpy as np

from . import _cffi
from ._cffi import ffi, lib
from ._scalar import as_real_scalar, is_complex_scalar


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        message = f'{name} must be an integer'
        raise TypeError(message)
    return int(value)


def _coordinate_index(value, count, name):
    index = _integer(value, name)
    if not 1 <= index <= count:
        message = f'{name} out of range: expected 1 <= index <= {count}'
        raise ValueError(message)
    return index


class _DescriptorAttrs(NamedTuple):
    num_vars: int
    order: int
    num_params: int
    param_order: int


class _NativeDescriptor:
    """Single Python owner of a shared MAD-NG descriptor allocation."""

    _owners_by_ptr: ClassVar[WeakValueDictionary[int, _NativeDescriptor]] = WeakValueDictionary()
    _tpsas: WeakValueDictionary[int, Tpsa]
    _complex_tpsas: WeakValueDictionary[int, ComplexTpsa]
    __slots__ = (
        'ptr',
        'address',
        'instances',
        'tpsas',
        'complex_tpsas',
        'degree_table',
        'subset_degrees',
        '__weakref__',
    )

    def __init__(self, ptr: Any) -> None:
        self.ptr = ptr
        self.degree_table: np.ndarray | None = None
        self.subset_degrees: dict[tuple[int, ...], np.ndarray] = {}
        self.address = int(ffi.cast('uintptr_t', ptr))
        self.instances: WeakValueDictionary[
            tuple[type, tuple[str, ...], tuple[str, ...]], Descriptor
        ] = WeakValueDictionary()
        self.tpsas: WeakValueDictionary[int, Tpsa] = WeakValueDictionary()
        self.complex_tpsas: WeakValueDictionary[int, ComplexTpsa] = WeakValueDictionary()

    @classmethod
    def lookup(cls, ptr: Any) -> _NativeDescriptor | None:
        """Find the live owner without adopting an unknown pointer."""
        if ptr == ffi.NULL:
            err_mess = 'Cannot wrap a null descriptor pointer'
            raise ValueError(err_mess)
        address = int(ffi.cast('uintptr_t', ptr))
        return cls._owners_by_ptr.get(address)

    @classmethod
    def from_ptr(cls, ptr: Any) -> _NativeDescriptor:
        """Reuse the owner or adopt a native allocation owned by the caller."""
        owner = cls.lookup(ptr)
        if owner is None:
            owner = cls(ptr)
            cls._owners_by_ptr[owner.address] = owner
        return owner

    @classmethod
    def create(
        cls,
        num_vars: int,
        order: int,
        num_params: int,
        param_order: int,
        max_orders: Sequence[int] | None,
    ) -> _NativeDescriptor:
        """Create or reuse the native algebra, independently of Python labels."""
        num_vars = _integer(num_vars, 'Variable count')
        num_params = _integer(num_params, 'Parameter count')
        order = _integer(order, 'Descriptor order')
        param_order = _integer(param_order, 'Descriptor parameter order')
        limit = lib.madng_tpsa_max_order()
        if num_vars < 1 or num_params < 0 or num_vars + num_params > lib.madng_tpsa_max_arguments():
            message = 'Invalid number of variables or parameters for the native algebra'
            raise ValueError(message)
        if order <= 0:
            message = 'Descriptor order must be positive'
            raise ValueError(message)
        if num_params > 0 and param_order <= 0:
            message = 'Descriptor parameter order must be positive'
            raise ValueError(message)
        if order > limit or not 0 <= param_order <= limit:
            message = f'Descriptor orders must not exceed the native limit {limit}'
            raise ValueError(message)

        if max_orders is not None:
            num_tot = num_vars + num_params
            max_orders_arr = [_integer(v, 'Individual order') for v in max_orders]
            if len(max_orders_arr) != num_tot:
                message = (
                    'Length of max_orders must have the length of var_names + param_names '
                    f'({num_tot}).'
                )
                raise ValueError(message)
            if any(max_order <= 0 for max_order in max_orders_arr):
                message = 'All max_orders must be positive'
                raise ValueError(message)
            if any(v > limit for v in max_orders_arr):
                message = f'Individual orders must not exceed the native limit {limit}'
                raise ValueError(message)
            ptr = lib.mad_desc_newvpo(num_vars, order, num_params, param_order, max_orders_arr)
        elif num_params > 0:
            ptr = lib.mad_desc_newvp(num_vars, order, num_params, param_order)
        else:
            ptr = lib.mad_desc_newv(num_vars, order)
        return cls.from_ptr(ptr)

    def query_attrs(self) -> _DescriptorAttrs:
        """Query the attributes of the owned native descriptor."""
        order_ptr = ffi.new('unsigned char*')
        num_params_ptr = ffi.new('int*')
        param_order_ptr = ffi.new('unsigned char*')

        num_vars = lib.mad_desc_getnv(self.ptr, order_ptr, num_params_ptr, param_order_ptr)

        return _DescriptorAttrs(
            num_vars=num_vars,
            order=order_ptr[0],
            num_params=num_params_ptr[0],
            param_order=param_order_ptr[0],
        )

    def __del__(self) -> None:
        ptr = getattr(self, 'ptr', None)
        if ptr is None:
            return
        self.ptr = None
        native_lib = getattr(_cffi, 'lib', None)
        if native_lib is not None:
            native_lib.mad_desc_del(ptr)


class Descriptor:
    """Algebraic space definition for one or more ``Tpsa`` series.

    Descriptors are immutable and can safely be used as dictionary keys.
    To change the algebra or its labels, construct a new descriptor.

    Parameters are appended after the variables in monomial tuples. For example,
    a descriptor with two variables and one parameter uses monomials of length
    three, where the last entry is the parameter order.
    """

    # Resolved lazily to avoid importing TPSA classes during Descriptor module import.
    _owner: _NativeDescriptor
    _ptr: Any
    var_names: tuple[str, ...]
    param_names: tuple[str, ...]
    _tpsas: WeakValueDictionary[int, Tpsa]
    _complex_tpsas: WeakValueDictionary[int, ComplexTpsa]
    __slots__ = (
        '_owner',
        '_ptr',
        'var_names',
        'param_names',
        '_tpsas',
        '_complex_tpsas',
        '__weakref__',
    )

    def __new__(
        cls,
        var_names: int | Sequence[str],
        order: int,
        *,
        param_names: int | Sequence[str] | None = None,
        param_order: int = 1,
        max_orders: Sequence[int] | None = None,
    ) -> Descriptor:
        """Create or reuse a descriptor: equivalent descriptors are interned.

        Parameters
        ----------
        var_names
            Variable names. Alternatively, an integer specifying the number of
            variables can be provided (in which case the variables are named
            automatically as v_0, v_1, v_2, ...).
        order
            Maximum combined order of variable and parameter monomials.
        param_names
            Parameter names. Alternatively, an integer specifying the number of
            parameters can be provided (in which case the parameters are named
            automatically as p_0, p_1, p_2, ...).
        param_order
            Maximum combined order of parameter monomials.
        max_orders
            Per-variable and per-parameter order caps. It must contain one positive
            entry per variable and parameter.
        """
        if isinstance(var_names, int):
            count = _integer(var_names, 'Variable count')
            if not 1 <= count <= lib.madng_tpsa_max_arguments():
                message = 'Invalid variable count'
                raise ValueError(message)
            var_names = tuple(f'v_{index}' for index in range(1, count + 1))
        if param_names is None:
            param_names = ()
        elif isinstance(param_names, int):
            count = _integer(param_names, 'Parameter count')
            if not 0 <= count <= lib.madng_tpsa_max_arguments():
                message = 'Invalid parameter count'
                raise ValueError(message)
            param_names = tuple(f'p_{index}' for index in range(1, count + 1))
        var_labels, param_labels = cls._validate_labels(var_names, param_names)
        if not var_labels:
            message = 'At least one variable is required'
            raise ValueError(message)
        owner = _NativeDescriptor.create(
            len(var_labels), order, len(param_labels), param_order, max_orders
        )
        attrs = owner.query_attrs()
        cls._validate_label_counts(attrs, var_labels, param_labels)
        descriptor = cls._from_native(owner, var_labels, param_labels)
        if attrs.order > order:
            warnings.warn(
                f'Order {order} was given, but it was overridden to {attrs.order}.',
                stacklevel=2,
            )

        return descriptor

    @staticmethod
    def _validate_labels(
        var_names: Sequence[str], param_names: Sequence[str]
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        if isinstance(var_names, str) or isinstance(param_names, str):
            message = 'Supply a sequence of labels, not a bare string'
            raise TypeError(message)
        var_labels = tuple(var_names)
        param_labels = tuple(param_names)
        if any(not isinstance(name, str) or not name for name in (*var_labels, *param_labels)):
            message = 'Coordinate labels must be nonempty strings'
            raise ValueError(message)
        if len(set(var_labels)) != len(var_labels):
            err_mess = 'Variable labels must be unique'
            raise ValueError(err_mess)
        if len(set(param_labels)) != len(param_labels):
            err_mess = 'Parameter labels must be unique'
            raise ValueError(err_mess)
        if set(var_labels) & set(param_labels):
            err_mess = 'A label cannot be both variable and parameter'
            raise ValueError(err_mess)
        return var_labels, param_labels

    @staticmethod
    def _validate_label_counts(
        attrs: _DescriptorAttrs, var_labels: tuple[str, ...], param_labels: tuple[str, ...]
    ) -> None:
        if len(var_labels) != attrs.num_vars or len(param_labels) != attrs.num_params:
            err_mess = (
                f'Native descriptor requires {attrs.num_vars} var_names and '
                f'{attrs.num_params} param_names, got '
                f'{len(var_labels)} and {len(param_labels)} labels'
            )
            raise ValueError(err_mess)

    @classmethod
    def _from_native(
        cls, owner: _NativeDescriptor, var_labels: tuple[str, ...], param_labels: tuple[str, ...]
    ) -> Descriptor:
        """Intern a labelled view of an already-owned native algebra."""
        key = (cls, var_labels, param_labels)
        existing = owner.instances.get(key)
        if existing is not None:
            return existing
        descriptor = object.__new__(cls)
        object.__setattr__(descriptor, '_owner', owner)
        object.__setattr__(descriptor, '_ptr', owner.ptr)
        object.__setattr__(descriptor, 'var_names', var_labels)
        object.__setattr__(descriptor, 'param_names', param_labels)
        object.__setattr__(descriptor, '_tpsas', owner.tpsas)
        object.__setattr__(descriptor, '_complex_tpsas', owner.complex_tpsas)
        owner.instances[key] = descriptor
        return descriptor

    def __setattr__(self, name: str, _value: Any) -> None:
        err_mess = f'{type(self).__name__} is immutable: cannot set {name!r}'
        raise AttributeError(err_mess)

    def __delattr__(self, name: str) -> None:
        err_mess = f'{type(self).__name__} is immutable: cannot delete {name!r}'
        raise AttributeError(err_mess)

    def to_dict(self) -> dict[str, Any]:
        """Return a dictionary representation of the descriptor."""
        attr = self._get_descriptor_attrs()
        if len(self.var_names) != attr.num_vars:
            raise ValueError(f'Expected {attr.num_vars} variables, got {len(self.var_names)}')
        if len(self.param_names) != attr.num_params:
            raise ValueError(f'Expected {attr.num_params} parameters, got {len(self.param_names)}')
        # Only specify max_order if it is non-trivial
        max_orders = tuple(int(v) for v in self.max_orders)
        defaults = (self.order,) * self.num_vars + (self.param_order,) * self.num_params
        return {
            '__class__': self.__class__.__name__,
            'var_names': self.var_names,
            'param_names': self.param_names,
            'order': attr.order,
            'param_order': attr.param_order,
            'max_orders': None if max_orders == defaults else max_orders,
        }

    @classmethod
    def from_dict(cls, dct) -> Descriptor:
        """Instantiate a Descriptor from a dictionary representation."""
        class_name = dct.get('__class__')
        if cls.__name__ != class_name:
            err_mess = f'Wrong dict: expected class {cls.__name__}, got {class_name}'
            raise ValueError(err_mess)
        for kk in ('var_names', 'param_names', 'order', 'param_order', 'max_orders'):
            if kk not in dct:
                raise ValueError(f'Missing required key: {kk}')
        return cls(
            var_names=dct['var_names'],
            param_names=dct['param_names'],
            order=dct['order'],
            param_order=dct['param_order'],
            max_orders=dct['max_orders'],
        )

    def union(self, other: Descriptor, *, restrict_order: bool = False) -> Descriptor:
        """Create a common descriptor containing both variable and parameter sets.

        By default, use the larger global orders and the larger per-label
        limits. With ``restrict_order=True``, use the smaller ones instead.
        A label present in only one descriptor retains its own limit, and a
        descriptor without parameters imposes no parameter-order restriction.
        All individual limits are capped by the resulting global orders, and
        the parameter order cannot exceed the total order.
        """
        if not isinstance(other, Descriptor):
            err_mess = 'Expected another Descriptor'
            raise TypeError(err_mess)
        if self is other:
            return self

        var_names = _merge_ordered(self.var_names, other.var_names)
        param_names = _merge_ordered(self.param_names, other.param_names)
        overlap = set(var_names) & set(param_names)
        if overlap:
            err_mess = f'Labels cannot be both variables and parameters: {overlap}'
            raise ValueError(err_mess)
        merge_order = min if restrict_order else max
        order = merge_order(self.order, other.order)
        if self.param_order > 0 and other.param_order > 0:
            param_order = merge_order(self.param_order, other.param_order)
        else:
            param_order = max(self.param_order, other.param_order)
        param_order = min(param_order, order)

        # Merge the limits for labels actually present in each descriptor.
        limits: dict[str, int] = {}
        for desc in (self, other):
            labels = (*desc.var_names, *desc.param_names)
            for name, limit in zip(labels, desc.max_orders, strict=True):
                limits[name] = merge_order(limits.get(name, limit), limit)

        defaults = (order,) * len(var_names) + (param_order,) * len(param_names)
        max_orders = tuple(
            min(limits[name], cap)
            for name, cap in zip((*var_names, *param_names), defaults, strict=True)
        )

        return type(self)(
            var_names=var_names,
            param_names=param_names,
            order=order,
            param_order=param_order,
            max_orders=None if max_orders == defaults else max_orders,
        )

    @property
    def ptr(self) -> Any:
        """Borrow the native algebra pointer; it does not identify the Python labels."""
        return self._ptr

    def _get_descriptor_attrs(self) -> _DescriptorAttrs:
        """Query the attributes of the GTPSA descriptor."""
        return self._owner.query_attrs()

    @property
    def num_vars(self) -> int:
        """Number of variables (excluding parameters) supported by the descriptor."""
        return len(self.var_names)

    @property
    def num_params(self) -> int:
        """Number of parameters supported by the descriptor."""
        return len(self.param_names)

    @property
    def order(self) -> int:
        """Maximum order supported by the descriptor."""
        return self._get_descriptor_attrs().order

    @property
    def param_order(self) -> int:
        """Combined parameter order cap of the descriptor."""
        return self._get_descriptor_attrs().param_order

    @property
    def monomial_length(self) -> int:
        """Length of a full monomial, equal to ``num_vars`` + ``num_params``."""
        return len(self.var_names) + len(self.param_names)

    @property
    def max_orders(self) -> tuple[int, ...]:
        """Per-variable and per-parameter maximum orders."""
        max_order_arr = ffi.new('unsigned char[]', self.monomial_length)
        lib.mad_desc_maxord(self._ptr, self.monomial_length, max_order_arr)
        return tuple(max_order_arr)

    def _degree_table(self, size: int) -> np.ndarray:
        """Cache phase-space and parameter degrees in native index order."""
        table = self._owner.degree_table
        if table is None or table.shape[1] < size:
            grown = np.empty((2, size), dtype=np.uint8)
            start = 0 if table is None else table.shape[1]
            if table is not None:
                grown[:, :start] = table
            po = ffi.new('unsigned char*')
            for i in range(start, size):
                total = lib.mad_desc_mono(self.ptr, i, 0, ffi.NULL, po)
                grown[0, i], grown[1, i] = total - po[0], po[0]
            grown.setflags(write=False)
            self._owner.degree_table = table = grown
        return table[:, :size]

    def _subset_degree_table(self, size: int, names: tuple[str, ...]) -> np.ndarray:
        """Cache the degree of an explicit group of named arguments."""
        labels = self.var_names + self.param_names
        if len(set(names)) != len(names) or any(name not in labels for name in names):
            err_mess = 'wrt must contain distinct known variable or parameter names'
            raise ValueError(err_mess)
        # Cache on native indices rather than Python labels, because differently
        # labelled descriptors can share the same native owner.
        indices = tuple(sorted(labels.index(name) for name in names))
        cache = self._owner.subset_degrees
        table = cache.get(indices)
        if table is None or table.size < size:
            grown = np.empty(size, dtype=np.uint8)
            start = 0 if table is None else table.size
            if table is not None:
                grown[:start] = table
            length = self.monomial_length
            mono = ffi.new('unsigned char[]', length)
            for i in range(start, size):
                lib.mad_desc_mono(self.ptr, i, length, mono, ffi.NULL)
                grown[i] = sum(mono[j] for j in indices)
            grown.setflags(write=False)
            cache[indices] = table = grown
        return table[:size]

    def is_valid_monomial(self, monomial: Sequence[object] | np.ndarray) -> bool:
        """Whether ``monomial`` is a valid representable monomial.

        Querying beyond order is illegal in the C API.
        """
        try:
            if len(monomial) != self.monomial_length:
                return False
        except TypeError:
            return False
        if any(isinstance(v, (bool, np.bool_)) for v in monomial):
            return False
        try:
            # CFFI performs integer conversion and unsigned-byte range checks.
            # tuple() also accepts array/range inputs (ffi.new does not).
            arr = ffi.new('unsigned char[]', tuple(monomial))
        except (TypeError, ValueError, OverflowError):
            return False
        return bool(lib.mad_desc_isvalidm(self._ptr, len(monomial), arr))

    @overload
    def monomial_index(self, monomials: Sequence[int]) -> int: ...

    @overload
    def monomial_index(self, monomials: Sequence[Sequence[int]]) -> np.ndarray: ...

    @overload
    def monomial_index(self, monomials: np.ndarray) -> int | np.ndarray: ...

    def monomial_index(
        self,
        monomials: Sequence[int] | Sequence[Sequence[int]] | np.ndarray,
    ) -> int | np.ndarray:
        """Return the coefficient-array index of one monomial or of each row of a batch."""
        rows = np.asarray(monomials)
        single = rows.ndim == 1
        if single:
            rows = rows.reshape(1, -1)
        length = self.monomial_length
        if rows.ndim != 2 or rows.shape[1] != length:
            message = (
                f'Invalid monomial shape {np.shape(monomials)}, '
                f'expected ({length},) or (n, {length})'
            )
            raise ValueError(message)
        if rows.dtype.kind not in 'iu':
            message = f'Monomial orders must be integers, got {rows.dtype}'
            raise TypeError(message)
        # numpy turns a bool mixed into a list of ints into an int.
        if not isinstance(monomials, np.ndarray):
            orders = (
                cast('Sequence[object]', monomials)
                if single
                else [
                    order for row in cast('Sequence[Sequence[object]]', monomials) for order in row
                ]
            )
            if any(isinstance(order, (bool, np.bool_)) for order in orders):
                message = 'Monomial orders must be integers, got a bool'
                raise TypeError(message)
        if rows.size and (rows.min() < 0 or rows.max() > 255):
            message = 'Monomial orders must be in [0, 255]'
            raise ValueError(message)
        orders_u8 = np.ascontiguousarray(rows, dtype=np.uint8)
        pointer = ffi.from_buffer('unsigned char[]', orders_u8)
        # mad_desc_idxm returns -1 for a monomial beyond the orders.
        indices = np.array(
            [
                lib.mad_desc_idxm(self._ptr, length, pointer + i * length)
                for i in range(len(orders_u8))
            ],
            dtype=np.int64,
        )
        invalid = np.flatnonzero(indices < 0)
        if invalid.size:
            message = (
                f'Invalid monomial {tuple(rows[invalid[0]].tolist())}: '
                'beyond the order or the parameter order of the descriptor'
            )
            raise ValueError(message)
        return int(indices[0]) if single else indices

    @overload
    def constant(self, value: SupportsComplex, /) -> ComplexTpsa: ...

    @overload
    def constant(self, value: SupportsFloat, /) -> Tpsa: ...

    def constant(self, value: SupportsFloat | SupportsComplex, /) -> Tpsa | ComplexTpsa:
        """Create a constant TPSA series on this descriptor."""
        if is_complex_scalar(value):
            t = self.complex_zero()
            t.const_part = value
            return t

        t = self.zero()
        t.const_part = as_real_scalar(value)
        return t

    def zero(self, order: int | None = None) -> Tpsa:
        """Create a zero TPSA series on this descriptor."""
        from .tpsa import Tpsa

        return Tpsa(self, truncation_order=order)

    def complex_zero(self, order: int | None = None) -> ComplexTpsa:
        """Create a zero complex TPSA series on this descriptor."""
        from .complex_tpsa import ComplexTpsa

        return ComplexTpsa(self, truncation_order=order)

    def polynomial(
        self,
        coeffs: Mapping[tuple[int, ...], SupportsFloat | SupportsComplex],
        *,
        order: int | None = None,
        force_complex: bool = False,
    ) -> Tpsa | ComplexTpsa:
        """Create a scalar TPSA from monomial coefficients on this descriptor.

        Complex-valued coefficients select the complex TPSA representation.
        """
        if force_complex or any(is_complex_scalar(value) for value in coeffs.values()):
            complex_result = self.complex_zero(order=order)
            for monomial, coefficient in coeffs.items():
                complex_result.set(monomial, coefficient)
            return complex_result
        result = self.zero(order=order)
        for monomial, coefficient in coeffs.items():
            result.set(monomial, cast('SupportsFloat', coefficient))
        return result

    @overload
    def var(
        self,
        index: int | str,
        value: SupportsFloat = 0.0,
        order: int | None = None,
    ) -> Tpsa: ...

    @overload
    def var(
        self,
        index: int | str,
        value: SupportsComplex,
        order: int | None = None,
    ) -> ComplexTpsa: ...

    def var(
        self,
        index: int | str,
        value: SupportsFloat | SupportsComplex = 0.0,
        order: int | None = None,
    ) -> Tpsa | ComplexTpsa:
        """Create identity variable ``index`` on this descriptor.

        The variable index starts from 1 and is expanded around ``value``.
        A variable label may be passed instead of an index. A complex value
        creates a ``ComplexTpsa``.
        """
        if order is not None and order <= 0:
            message = 'Variable order must be positive'
            raise ValueError(message)

        variable_index = self._var_index(index)
        if is_complex_scalar(value):
            t = self.complex_zero(order=order)
            value = complex(value)
            lib.mad_ctpsa_setvar_r(t.ptr, value.real, value.imag, variable_index, 0.0, 0.0)
            return t

        t = self.zero(order=order)
        lib.mad_tpsa_setvar(t.ptr, as_real_scalar(value), variable_index, 0.0)
        return t

    @overload
    def vars(self, values: Sequence[SupportsComplex]) -> tuple[ComplexTpsa, ...]: ...

    @overload
    def vars(self, values: Sequence[SupportsFloat] | None = None) -> tuple[Tpsa, ...]: ...

    @overload
    def vars(
        self, values: Sequence[SupportsFloat | SupportsComplex]
    ) -> tuple[Tpsa | ComplexTpsa, ...]: ...

    def vars(
        self, values: Sequence[SupportsFloat | SupportsComplex] | None = None
    ) -> tuple[Tpsa | ComplexTpsa, ...]:
        """Create identity series for all variables on this descriptor.

        If ``values`` is provided, each variable is expanded around the
        corresponding value. Complex values create ``ComplexTpsa`` series.
        """
        if values is None:
            values = [0.0] * self.num_vars
        if len(values) != self.num_vars:
            message = 'Values must contain one entry per variable'
            raise ValueError(message)
        return tuple(self.var(index, value) for index, value in enumerate(values, start=1))

    @overload
    def param(
        self,
        index: int | str,
        value: SupportsComplex,
    ) -> ComplexTpsa: ...

    @overload
    def param(
        self,
        index: int | str,
        value: SupportsFloat = 0.0,
    ) -> Tpsa: ...

    def param(
        self,
        index: int | str,
        value: SupportsFloat | SupportsComplex = 0.0,
    ) -> Tpsa | ComplexTpsa:
        """Create identity parameter ``index`` on this descriptor.

        The parameter index starts from 1. Parameters are appended after
        variables in monomial tuples. A parameter label may be passed instead of
        an index. A complex value creates a ``ComplexTpsa``.

        The created TPSA will automatically be of order 1; for higher orders
        instantiate a new constant TPSA with the desired order and manually
        call :meth:`madng_tpsa.Tpsa.set` to set the desired parameter coefficient.
        """
        order = 1
        parameter_index = self._param_index(index)
        if is_complex_scalar(value):
            t = self.complex_zero(order=order)
            value = complex(value)
            lib.mad_ctpsa_setprm_r(t.ptr, value.real, value.imag, parameter_index)
            return t

        t = self.zero(order=order)
        lib.mad_tpsa_setprm(t.ptr, as_real_scalar(value), parameter_index)
        return t

    def _var_index(self, variable: int | str) -> int:
        if isinstance(variable, str):
            try:
                return self.var_names.index(variable) + 1
            except ValueError as exc:
                raise KeyError(variable) from exc
        return _coordinate_index(variable, self.num_vars, 'Variable index')

    def _param_index(self, parameter: int | str) -> int:
        if isinstance(parameter, str):
            try:
                return self.param_names.index(parameter) + 1
            except ValueError as exc:
                raise KeyError(parameter) from exc
        return _coordinate_index(parameter, self.num_params, 'Parameter index')

    def var_or_param_index(self, name_or_index: int | str) -> int:
        """Return the 1-based combined variable/parameter index for ``name_or_index``."""
        if isinstance(name_or_index, str):
            if name_or_index in self.var_names:
                return self.var_names.index(name_or_index) + 1
            if name_or_index in self.param_names:
                return self.num_vars + self.param_names.index(name_or_index) + 1
            raise KeyError(name_or_index)

        return _coordinate_index(
            name_or_index, self.num_vars + self.num_params, 'Variable or parameter index'
        )

    @overload
    def params(self, values: Sequence[SupportsComplex]) -> tuple[ComplexTpsa, ...]: ...

    @overload
    def params(self, values: Sequence[SupportsFloat] | None = None) -> tuple[Tpsa, ...]: ...

    @overload
    def params(
        self, values: Sequence[SupportsFloat | SupportsComplex]
    ) -> tuple[Tpsa | ComplexTpsa, ...]: ...

    def params(
        self, values: Sequence[SupportsFloat | SupportsComplex] | None = None
    ) -> tuple[Tpsa | ComplexTpsa, ...]:
        """Create identity series for all parameters on this descriptor.

        If ``values`` is provided, each parameter is expanded around the
        corresponding value. Complex values create ``ComplexTpsa`` series.
        """
        if values is None:
            values = [0.0] * self.num_params
        if len(values) != self.num_params:
            message = 'Values must contain one entry per parameter'
            raise ValueError(message)
        return tuple(self.param(index, value) for index, value in enumerate(values, start=1))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Descriptor):
            return NotImplemented
        return (
            type(self) is type(other)
            and self._owner is other._owner
            and self.var_names == other.var_names
            and self.param_names == other.param_names
        )

    def __hash__(self) -> int:
        return hash(
            (
                type(self),
                self._owner.address,
                self.var_names,
                self.param_names,
            )
        )

    def __repr__(self) -> str:
        attrs = self._get_descriptor_attrs()

        if attrs.num_params:
            return (
                f'<Descriptor(var_names={self.var_names!r}, order={attrs.order}, '
                f'param_names={self.param_names!r}, param_order={attrs.param_order})>'
            )

        return f'<Descriptor(var_names={self.var_names!r}, order={attrs.order})>'


def _merge_ordered(*iterables):
    """Merge iterables, removing duplicates while preserving order."""
    return tuple(dict.fromkeys(item for iterable in iterables for item in iterable))
