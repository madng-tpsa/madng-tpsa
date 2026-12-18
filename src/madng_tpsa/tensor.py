"""Wrapper for multidimensional collections of TPSAs.

The native MAD-NG library represents any map (of any rank) as an array of TPSA
pointers rather than as a separate C object. This module provides a small
Python container around such an array, and adds map operations as methods to it.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product
from numbers import Integral
from typing import (
    TYPE_CHECKING,
    Generic,
    Literal,
    SupportsComplex,
    SupportsFloat,
    SupportsIndex,
    cast,
    overload,
)

from ._typing import TpsaSeriesT

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from typing import Any, Self

    from ._typing import (
        BasisTransformation,
        DerivativeGroup,
        DerivativeSpec,
        Nested,
        Scalar,
        SubstitutionGroup,
        TpsaSeries,
    )
    from .formatting import FormatStringStyle, FormatStyle, LatexExpression, PrintableTable

import json
from math import factorial, prod
from operator import index
from pathlib import Path
from string import ascii_letters

import numpy as np

from ._cffi import ffi, lib
from ._derivatives import resolve_derivative_orders
from ._json import TpsaJSONDecoder, TpsaJSONEncoder
from .complex_tpsa import ComplexTpsa
from .descriptor import Descriptor
from .formatting import _format_tensor, format_polynomial
from .tpsa import Tpsa


def _flatten_nested(components: Nested[TpsaSeries]) -> tuple[list[TpsaSeries], tuple[int, ...]]:
    """Flatten nested TPSAs and infer a rectangular shape."""
    if isinstance(components, (Tpsa, ComplexTpsa)):
        return [components], ()
    if isinstance(components, np.ndarray) and components.ndim == 0:
        return _flatten_nested(components.item())

    if not isinstance(components, (Sequence, np.ndarray)) or isinstance(
        components, (str, bytes, bytearray)
    ):
        err_mess = 'Expected a TPSA or a sequence of TPSAs'
        raise TypeError(err_mess)
    if len(components) == 0:
        err_mess = 'Empty dimensions are not supported'
        raise ValueError(err_mess)

    flat: list[TpsaSeries] = []
    child_shape: tuple[int, ...] | None = None

    for i, item in enumerate(components):
        cc, shape = _flatten_nested(item)
        if child_shape is None:
            child_shape = shape
        elif shape != child_shape:
            err_mess = f'Ragged tensor at index {i}: expected {child_shape}, got {shape}'
            raise ValueError(err_mess)
        flat.extend(cc)

    assert child_shape is not None
    return flat, (len(components), *child_shape)


def _align_descriptors(
    left: Tpsa | ComplexTpsa | TpsaTensor,
    right: Tpsa | ComplexTpsa | TpsaTensor,
    *,
    extend_left: bool = False,
    extend_right: bool = False,
    allow_var_reordering: bool = False,
):
    """Reconcile descriptors and promote both operands to complex if needed.

    Promotion must be applied to the converted operands that are
    actually returned.
    """
    from .vector import TpsaVector

    if not isinstance(left, (TpsaTensor, Tpsa, ComplexTpsa)) or not isinstance(
        right, (TpsaTensor, Tpsa, ComplexTpsa)
    ):
        return left, right, False
    # Elementwise arithmetic requires identical variable order. Composition
    # can match equivalent sets of input variables by descriptor label.
    left_vars = left.descriptor.var_names
    right_vars = right.descriptor.var_names
    if allow_var_reordering:
        compatible = set(left_vars) == set(right_vars)
    else:
        compatible = left_vars == right_vars
    if not compatible:
        err_mess = 'Incompatible descriptor variables or variable order'
        raise ValueError(err_mess)

    common = left.descriptor.union(right.descriptor)
    if extend_left and isinstance(left, TpsaVector):
        res_left = left.extend_descriptor(common) if common is not left.descriptor else left
    else:
        res_left = left.change_descriptor(common) if common is not left.descriptor else left
    if extend_right and isinstance(right, TpsaVector):
        res_right = right.extend_descriptor(common) if common is not right.descriptor else right
    else:
        res_right = right.change_descriptor(common) if common is not right.descriptor else right

    complex_needed = (
        isinstance(res_left, ComplexTpsa)
        or isinstance(res_right, ComplexTpsa)
        or (isinstance(res_left, TpsaTensor) and res_left.is_complex)
        or (isinstance(res_right, TpsaTensor) and res_right.is_complex)
    )
    if complex_needed:
        if isinstance(res_left, Tpsa):
            res_left = ComplexTpsa.from_tpsa(res_left)
        elif isinstance(res_left, TpsaTensor) and not res_left.is_complex:
            res_left = res_left.to_complex()
        if isinstance(res_right, Tpsa):
            res_right = ComplexTpsa.from_tpsa(res_right)
        elif isinstance(res_right, TpsaTensor) and not res_right.is_complex:
            res_right = res_right.to_complex()

    return res_left, res_right, complex_needed


def _c_strides(shape: Sequence[int]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    for axis in range(len(shape) - 2, -1, -1):
        strides[axis] = strides[axis + 1] * shape[axis + 1]
    return tuple(strides)


class TpsaTensor(Generic[TpsaSeriesT]):
    """Multidimensional collection of TPSA components.

    TpsaTensor supports NumPy-style indexing, slicing, and transposition.
    Tensor operations include elementwise arithmetic, matrix multiplication,
    general contractions, and polynomial-map composition.

    Notes
    -----
    Construction copies each supplied polynomial by default. Pass copy=False
    to share mutable scalars explicitly. Basic views share allocations;
    advanced indexing copies values, and select(copy=False) shares them.
    Component and coefficient assignments mutate existing allocations. The
    descriptor, native pointers and component references remain stable.
    """

    __slots__ = (
        '_flat',
        '_pointer_array',
        '_shape',
        '_strides',
        '_offset',
        '_descriptor',
        '_is_complex',
        '_pointer_cache',
    )
    __array_priority__ = 1000
    _flat: tuple[TpsaSeriesT, ...]
    _pointer_array: ffi.CData
    _shape: tuple[int, ...]
    _strides: tuple[int, ...]
    _offset: int
    _descriptor: Descriptor
    _is_complex: bool
    _pointer_cache: ffi.CData | None

    # ===================================
    # === Construction and Access API ===
    # ===================================

    def __init__(
        self,
        components: Nested[TpsaSeriesT],
        *,
        shape: Sequence[int] | None = None,
        copy: bool = True,
    ) -> None:
        """Create a multidimensional tensor of TPSA components.

        A TpsaTensor stores a rectangular collection of TPSA series with an
        arbitrary number of dimensions. Components can be supplied as a flat
        sequence with an explicit shape, or as a nested sequence from which
        the shape is inferred.

        All components must share the same Descriptor. If any component is a
        ComplexTpsa, all real components are automatically promoted to complex.
        Each supplied scalar is copied unless copy=False. Real-to-complex
        promotion always allocates a new scalar.

        Parameters
        ----------
        components : nested sequence of Tpsa or ComplexTpsa
            Components of the tensor, provided as a sequence of TPSA series.
            Nested sequences must be rectangular, with consistent dimensions
            at every level.

            Components are stored in row-major (C-style) order. Numerical
            scalars are not accepted; each component must be a TPSA series.

        shape : sequence of int, optional
            Shape of the tensor, specified as a tuple or sequence of positive
            integers. If omitted, the shape is inferred from the nesting of
            `components`.

            An explicit shape allows a flat sequence of components to be
            interpreted as a multidimensional tensor. The product of the
            dimensions must equal the number of supplied components.

        copy : bool, optional
            Copy supplied polynomial values (default True). False shares mutable
            scalar allocations, except when promotion is required.

        Examples
        --------
        Create a one-dimensional tensor:

        >>> d = Descriptor(var_names=('x', 'px'), order=4)
        >>> x, px = d.vars()
        >>> a, b, c, e = x, px, x + px, x * px
        >>> tensor = TpsaTensor([a, b, c, e])
        >>> tensor.shape
        (4,)

        Create a two-dimensional tensor from a flat sequence:

        >>> tensor = TpsaTensor([a, b, c, e], shape=(2, 2))
        >>> tensor.shape
        (2, 2)

        Alternatively, use a nested sequence:

        >>> tensor = TpsaTensor([[a, b], [c, e]])
        >>> tensor.shape
        (2, 2)

        NumPy object arrays are also accepted:

        >>> tensor = TpsaTensor(
        ...     np.array([[a, b], [c, e]], dtype=object)
        ... )

        The nesting determines the number of dimensions:

        >>> tensor = TpsaTensor([[[a, b], [c, e]]])
        >>> tensor.shape
        (1, 2, 2)

        Mixed real and complex components are promoted to complex:

        >>> tensor = TpsaTensor([x, 1j * px])
        >>> tensor.is_complex
        True
        """
        # Infer the shape from the shape of components, if present
        data, inferred_shape = _flatten_nested(components)
        dims = inferred_shape if shape is None else tuple(shape)

        if not dims or any(
            isinstance(n, (bool, np.bool_)) or not isinstance(n, int) or n < 1 for n in dims
        ):
            err_mess = "Attribute 'shape' must contain positive integer dimensions"
            raise ValueError(err_mess)
        if shape is not None and inferred_shape not in (dims, (prod(dims),)):
            err_mess = f'Input shape {inferred_shape} incompatible with {dims}'
            raise ValueError(err_mess)

        if len(data) != prod(dims):
            err_mess = f'Shape {dims} requires {prod(dims)} TPSAs; got {len(data)}'
            raise ValueError(err_mess)
        if any(not isinstance(v, (Tpsa, ComplexTpsa)) for v in data):
            err_mess = 'All entries must be TPSAs'
            raise TypeError(err_mess)

        descriptor = data[0].descriptor
        if any(v.descriptor is not descriptor for v in data[1:]):
            err_mess = 'All entries must share the same Descriptor'
            raise ValueError(err_mess)

        strides = [1] * len(dims)
        for axis in range(len(dims) - 2, -1, -1):
            strides[axis] = strides[axis + 1] * dims[axis + 1]

        self._is_complex = any(isinstance(tt, ComplexTpsa) for tt in data)
        data = [
            ComplexTpsa.from_tpsa(tt)
            if self._is_complex and isinstance(tt, Tpsa)
            else tt.copy()
            if copy
            else tt
            for tt in data
        ]
        self._flat = tuple(cast('Sequence[TpsaSeriesT]', data))
        self._pointer_array = ffi.new('void*[]', [tt.ptr for tt in self._flat])
        self._shape = dims
        self._strides = tuple(strides)
        self._offset = 0
        self._descriptor = descriptor
        self._pointer_cache = None

    def _new_like(self, components: Sequence[TpsaSeriesT]) -> Self:
        """Create a new tensor with the same structure."""
        return type(self)(components, shape=self.shape, copy=False)

    @classmethod
    def _parse_dict(
        cls, dct: dict[str, Any]
    ) -> tuple[Descriptor, tuple[int], Sequence[TpsaSeries]]:
        """Parse and validate a tensor dictionary without consuming it."""
        # Only the top-level keys are popped; nested parsers are read-only.
        dct = dct.copy()
        class_name = dct.pop('__class__', None)
        if cls.__name__ != class_name:
            err_mess = f'Wrong dict: expected class {cls.__name__}, got {class_name}'
            raise ValueError(err_mess)
        desc_dct = dct.pop('descriptor', None)
        if desc_dct is None:
            err_mess = 'Descriptor is missing in the dictionary'
            raise ValueError(err_mess)
        descriptor = Descriptor.from_dict(desc_dct)
        shape = dct.pop('shape')
        if shape is None:
            err_mess = 'Shape is missing in the dictionary'
            raise ValueError(err_mess)
        shape = tuple(shape)
        flat = dct.pop('flat', None)
        if flat is None:
            err_mess = 'Flat list is missing in the dictionary'
            raise ValueError(err_mess)
        if prod(shape) != len(flat):
            err_mess = f'Incompatible size in dictionary! Expected {prod(shape)}, got {len(flat)}.'
            raise ValueError(err_mess)
        tpsa_flat = []
        for tpsa_dct in flat:
            this_cls = tpsa_dct.get('__class__', None)
            if this_cls is None:
                err_mess = "Missing '__class__' key in TPSA dict."
                raise ValueError(err_mess)
            if this_cls == 'ComplexTpsa':
                tpsa_flat.append(ComplexTpsa.from_dict(tpsa_dct, descriptor=descriptor))
            elif this_cls == 'Tpsa':
                tpsa_flat.append(Tpsa.from_dict(tpsa_dct, descriptor=descriptor))
            else:
                err_mess = f'Unsupported class {this_cls} in TPSA dict.'
                raise ValueError(err_mess)
        if dct:
            err_mess = f'Unexpected entries in dictionary: {dct.keys()}.'
            raise ValueError(err_mess)
        return descriptor, shape, tpsa_flat

    @classmethod
    def from_dict(cls, dct: dict[str, Any]) -> Self:
        """Restore independent coefficients without modifying the input dictionary."""
        _, shape, tpsa_flat = cls._parse_dict(dct)
        return cls(tpsa_flat, shape=shape, copy=False)

    def to_dict(self, tol: float = 0.0) -> dict[str, Any]:
        """Return a dictionary representation of a TpsaTensor."""
        dct: dict[str, Any] = {
            '__class__': type(self).__name__,
            'descriptor': self.descriptor.to_dict(),
            'shape': self.shape,
        }
        flat = []
        # Only store the TPSAs from the partial view
        for tpsa in self.flat:
            tpsa_dct = tpsa.to_dict(tol=tol, store_descriptor=False)
            flat.append(tpsa_dct)
        dct['flat'] = flat
        return dct

    @classmethod
    def from_json(cls, file: str | Path) -> Self:
        """Load a TPSA tensor from a JSON file or string."""
        try:
            with Path(file).open('r') as fp:
                dct = json.load(fp, cls=TpsaJSONDecoder)
        except (OSError, FileNotFoundError) as e:
            if isinstance(file, Path):
                raise e
            dct = json.loads(file, cls=TpsaJSONDecoder)
        return cls.from_dict(dct=dct)

    def to_json(self, *, file: str | Path | None = None, tol: float = 0.0) -> str:
        """Store to a JSON file if specified. Return a JSON string representation of the TPSA."""
        dct = self.to_dict(tol=tol)
        if file is not None:
            with Path(file).open('w') as fp:
                json.dump(dct, fp, cls=TpsaJSONEncoder)
        return json.dumps(dct, cls=TpsaJSONEncoder)

    def copy(self) -> Self:
        """Return independent storage and an independent TPSA for each slot.

        Copy only the logical components of this tensor or view, in row-major
        order. Repeated references become separate copies. The descriptor is
        shared and the concrete built-in container type is preserved.
        """
        return self._new_like([tpsa.copy() for tpsa in self.flat])

    def __copy__(self) -> Self:
        """Use the safe polynomial-copy semantics of ``copy()``."""
        return self.copy()

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        """Copy polynomial values, retaining the common descriptor.

        As with ``copy()``, each slot gets its own TPSA. Internal scalar alias
        relationships are deliberately not reproduced.
        """
        result = self.copy()
        memo[id(self)] = result
        return result

    def change_descriptor(
        self,
        descriptor: Descriptor,
        *,
        var_name_map: Mapping[str, str] | None = None,
        param_name_map: Mapping[str, str] | None = None,
        truncate: bool = False,
        truncation_order: int | None = None,
    ) -> Self:
        """Convert the TpsaTensor to a new descriptor."""
        return self._new_like(
            [
                tpsa.change_descriptor(
                    descriptor,
                    var_name_map=var_name_map,
                    param_name_map=param_name_map,
                    truncate=truncate,
                    truncation_order=truncation_order,
                )
                for tpsa in self.flat
            ]
        )

    def _storage_indices(self) -> list[int]:
        """Map logical C-order indices to backing storage, including negative strides."""
        return [
            self._offset + sum(i * stride for i, stride in zip(idx, self._strides, strict=True))
            for idx in product(*(range(n) for n in self._shape))
        ]

    @staticmethod
    def _is_advanced_index(key: object) -> bool:
        """Return whether the key contains an advanced index."""
        items = key if isinstance(key, tuple) else (key,)
        return any(isinstance(item, (list, tuple, range, np.ndarray)) for item in items)

    def _basic_index(self, key: object) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
        """Parse NumPy-style basic indexing, returning offset/shape/strides."""
        if isinstance(key, tuple) and not key:
            error_message = 'Empty index tuple is not supported'
            raise IndexError(error_message)
        items = list(key if isinstance(key, tuple) else (key,))
        if sum(item is Ellipsis for item in items) > 1:
            error_message = 'Only one ellipsis is allowed'
            raise IndexError(error_message)
        used = sum(item is not Ellipsis and item is not None for item in items)
        if used > self.rank:
            error_message = 'Too many indices'
            raise IndexError(error_message)
        pos = next((i for i, item in enumerate(items) if item is Ellipsis), None)
        if pos is not None:
            items[pos : pos + 1] = [slice(None)] * (self.rank - used)
        else:
            items += [slice(None)] * (self.rank - used)

        shape: list[int] = []
        strides: list[int] = []
        offset = self._offset
        axis = 0
        for item in items:
            if item is None:
                shape.append(1)
                strides.append(0)
                continue
            dim = self.shape[axis]
            stride = self._strides[axis]
            axis += 1
            if isinstance(item, slice):
                start, stop, step = item.indices(dim)
                count = len(range(start, stop, step))
                if count == 0:
                    error_message = 'Empty TPSA tensor views are not supported'
                    raise IndexError(error_message)
                offset += start * stride
                shape.append(count)
                strides.append(step * stride)
            else:
                if isinstance(item, (bool, np.bool_)):
                    error_message = 'Boolean indices are not supported'
                    raise TypeError(error_message)
                if not isinstance(item, SupportsIndex):
                    error_message = 'Tensor indices must be integers, slices, or ellipsis'
                    raise TypeError(error_message)
                idx = index(item)
                if not -dim <= idx < dim:
                    error_message = f'Index {idx} out of bounds for axis {axis - 1}'
                    raise IndexError(error_message)
                offset += (idx % dim) * stride
        return offset, tuple(shape), tuple(strides)

    def _advanced_index(self, key: object) -> np.ndarray:
        """Return backing-storage indices for NumPy-style advanced indexing."""
        offsets = None
        for axis, (dim, stride) in enumerate(zip(self.shape, self._strides, strict=True)):
            shape = (1,) * axis + (dim,) + (1,) * (self.rank - axis - 1)
            coordinates = np.arange(dim, dtype=np.intp).reshape(shape)
            coordinates = np.broadcast_to(coordinates, self.shape)
            selected = coordinates[cast('Any', key)]
            contribution = selected * stride
            offsets = contribution if offsets is None else offsets + contribution
        result = np.asarray(offsets, dtype=np.intp) + self._offset
        if result.size == 0:
            error_message = 'Empty TPSA tensors are not supported'
            raise IndexError(error_message)
        return result

    def _view(
        self, offset: int, shape: tuple[int, ...], strides: tuple[int, ...]
    ) -> TpsaTensor[TpsaSeriesT]:
        """Return a shared-storage tensor view, never a partial TpsaMap."""
        view = object.__new__(TpsaTensor)
        view._flat = self._flat
        view._pointer_array = self._pointer_array
        view._shape = shape
        view._strides = strides
        view._offset = offset
        view._descriptor = self._descriptor
        view._is_complex = self._is_complex
        view._pointer_cache = None
        return view

    def _normalise_key(self, key):
        return key

    def select(self, key, *, copy=False):
        """Select components; share allocations unless copy=True.

        Basic selections are strided views. Advanced selections gather
        references into new metadata, and may contain aliases when indices
        repeat. Explicit copy=True makes independent polynomial values.
        """
        key = self._normalise_key(key)
        if self._is_advanced_index(key):
            indices = self._advanced_index(key)
            if indices.ndim == 0:
                value = self._flat[int(indices.item())]
                return value.copy() if copy else value
            components = [self._flat[int(i)] for i in indices.flat]
            return TpsaTensor(components, shape=indices.shape, copy=copy)
        offset, shape, strides = self._basic_index(key)
        if not shape:
            value = self._flat[offset]
            return value.copy() if copy else value
        view = self._view(offset, shape, strides)
        return view.copy() if copy else view

    def __getitem__(self, key: object) -> TpsaSeriesT | TpsaTensor[TpsaSeriesT]:
        """Return a scalar reference, basic view, or independent advanced selection."""
        key = self._normalise_key(key)
        return self.select(key, copy=self._is_advanced_index(key))

    def __setitem__(self, key, value) -> None:
        """Assign polynomial values in place, including to advanced selections.

        Validate all conversions before writing. Snapshot overlapping source
        allocations only when an earlier write could change a later read.
        Repeated destinations use the last assignment in logical C order.
        """
        selected = self.select(key)
        if isinstance(selected, TpsaTensor):
            targets = selected.flat
            if isinstance(value, TpsaTensor):
                if value.shape != selected.shape:
                    raise ValueError(f'Expected shape {selected.shape}, got {value.shape}')
                sources = value.flat
            elif isinstance(value, (Tpsa, ComplexTpsa)) or np.isscalar(value):
                sources = (value,) * len(targets)
            else:
                message = 'Expected a TPSA, scalar or TpsaTensor'
                raise TypeError(message)
        else:
            targets, sources = (selected,), (value,)
        prepared = [dst._prepare_assignment(src) for dst, src in zip(targets, sources, strict=True)]
        written = set()
        for i, (dst, src) in enumerate(zip(targets, prepared, strict=True)):
            if isinstance(src, (Tpsa, ComplexTpsa)) and src.ptr in written:
                prepared[i] = src.copy()
            if src is not dst:
                written.add(dst.ptr)
        for dst, src in zip(targets, prepared, strict=True):
            dst._assign_prepared(src)

    def _inplace(self, other, op):
        """Apply arithmetic to existing component allocations, with alias safety."""
        targets = self.flat
        if isinstance(other, TpsaTensor):
            if other.shape != self.shape:
                raise ValueError(f'Expected shape {self.shape}, got {other.shape}')
            sources = other.flat
        elif isinstance(other, np.ndarray) and other.ndim:
            if other.shape != self.shape:
                raise ValueError(f'Expected shape {self.shape}, got {other.shape}')
            sources = tuple(other.flat)
        else:
            sources = (other,) * len(targets)
        prepared = [
            src
            if op == 'pow' and isinstance(src, (int, np.integer))
            else dst._prepare_assignment(src)
            for dst, src in zip(targets, sources, strict=True)
        ]
        # Each logical result uses the original coefficients. If shared
        # targets repeat, only their final logical result survives.
        last = {dst.ptr: i for i, dst in enumerate(targets)}
        written = set()
        for i, (dst, src) in enumerate(zip(targets, prepared, strict=True)):
            if last[dst.ptr] != i:
                continue
            if isinstance(src, (Tpsa, ComplexTpsa)) and src.ptr in written:
                prepared[i] = src.copy()
            written.add(dst.ptr)
        for i, (dst, src) in enumerate(zip(targets, prepared, strict=True)):
            if last[dst.ptr] == i:
                dst._inplace(src, op)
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
            return NotImplemented  # Composition rebinds; it never mutates operands.
        return self._inplace(other, 'pow')

    def __len__(self) -> int:
        """Return the size of the first dimension of the tensor."""
        return self._shape[0]

    def __iter__(self) -> Iterator[TpsaSeriesT | TpsaTensor[TpsaSeriesT]]:
        """Return an iterator over the first dimension of the tensor."""
        return (self[i] for i in range(len(self)))

    def __contains__(self, tpsa: TpsaSeries) -> bool:
        """Test object identity among components, *not* polynomial equality."""
        return any(t is tpsa for t in self.flat)

    def _format_component_names(self) -> tuple[str, ...] | None:
        """Return output names for named vectors, or None for indexed tensors."""
        return None

    @overload
    def format(
        self,
        style: FormatStringStyle = 'unicode',
        *,
        max_tpsa: int | None = None,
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
        max_tpsa: int | None = None,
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
        max_tpsa: int | None = None,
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
        max_tpsa: int | None = None,
        max_terms: int | None = None,
        coeff_spec: str | None = None,
        force_momenta: tuple[str, ...] = (),
        tol: float | None = None,
    ) -> str | PrintableTable: ...

    def format(
        self,
        style: FormatStyle = 'unicode',
        *,
        max_tpsa: int | None = None,
        max_terms: int | None = None,
        coeff_spec: str | None = None,
        force_momenta: tuple[str, ...] = (),
        tol: float | None = None,
    ) -> str | PrintableTable:
        """Format the tensor as text, a Rich table, or LaTeX mathematics."""
        return _format_tensor(
            self.flat,
            self.shape,
            self.descriptor.var_names + self.descriptor.param_names,
            names=self._format_component_names(),
            style=style,
            max_tpsa=max_tpsa,
            max_terms=max_terms,
            coeff_spec=coeff_spec,
            force_momenta=force_momenta,
            tol=tol,
        )

    def __repr__(self) -> str:
        """Return a compact, human-readable tensor representation."""
        name = type(self).__name__
        components = [format_polynomial(tpsa, max_terms=3, tol=1e-16) for tpsa in self.flat[:3]]
        if self.size > 3:
            components.append('...')
        formatted = ', '.join(components)
        return f'<{name}(shape={self.shape}, size={self.size}, components=[{formatted}])>'

    def norm(self) -> float:
        """Return the native vector norm (sum of component coefficient norms)."""
        if self.is_complex:
            return float(lib.mad_ctpsa_mnrm(self.size, self.pointer_array))
        return float(lib.mad_tpsa_mnrm(self.size, self.pointer_array))

    def is_close(self, other: TpsaTensor, *, atol: float = 1e-12, rtol: float = 1e-10) -> bool:
        """Compare corresponding coefficients of tensors on the same descriptor."""
        return (
            isinstance(other, TpsaTensor)
            and self.shape == other.shape
            and self.descriptor is other.descriptor
            and all(
                a.is_close(b, atol=atol, rtol=rtol)
                for a, b in zip(self.flat, other.flat, strict=True)
            )
        )

    # ==================
    # === Attributes ===
    # ==================

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the shape of the tensor as a tuple of dimensions."""
        return self._shape

    @property
    def rank(self) -> int:
        """Return the number of dimensions of the tensor."""
        return len(self._shape)

    @property
    def size(self) -> int:
        """Return the total number of TPSAs in the tensor."""
        return prod(self._shape)

    @property
    def flat(self) -> tuple[TpsaSeriesT, ...]:
        """Return a tuple of current scalar references in logical C order.

        The tuple is immutable; its mutable TPSAs remain linked to the tensor.
        """
        return tuple(self._flat[i] for i in self._storage_indices())

    @property
    def T(self) -> TpsaTensor[TpsaSeriesT]:  # noqa: N802
        """Transpose view (all axes reversed, like NumPy's ``.T``)."""
        return self.transpose()

    @property
    def pointer_array(self) -> ffi.CData:
        """Borrow native pointers in logical order; valid while this tensor lives.

        Component allocations never change. Non-contiguous views cache a
        packed pointer array once. Do not write/free pointer entries; native
        writes mutate the corresponding shared polynomial values.
        """
        if (
            self._offset == 0
            and self.size == len(self._flat)
            and self._strides == _c_strides(self.shape)
        ):
            return self._pointer_array
        if self._pointer_cache is None:
            self._pointer_cache = ffi.new('void*[]', [t.ptr for t in self.flat])
        return self._pointer_cache

    @property
    def descriptor(self):
        """Return the descriptor associated with the tensor."""
        return self._descriptor

    @property
    def num_vars(self) -> int:
        """Return the number of descriptor variables."""
        return self.descriptor.num_vars

    @property
    def num_params(self) -> int:
        """Return the number of descriptor parameters."""
        return self.descriptor.num_params

    @property
    def degree(self) -> int:
        """Return the maximum degree of the tensor's polynomials."""
        return max(tpsa.degree for tpsa in self.flat)

    @property
    def truncation_order(self) -> int:
        """Return the truncation order of the tensor."""
        orders = {tpsa.truncation_order for tpsa in self.flat}
        if len(orders) != 1:
            err_mess = (
                'Tensor components have different truncation orders. '
                "Use 'truncation_orders' instead."
            )
            raise ValueError(err_mess)
        return orders.pop()

    @property
    def truncation_orders(self) -> np.ndarray:
        """Return the truncation orders per TPSA in the tensor."""
        return np.asarray([tpsa.truncation_order for tpsa in self.flat]).reshape(self.shape)

    @property
    def const_part(self) -> np.ndarray:
        """Return independent constants; assignment changes coefficients in place."""
        dtype = complex if self.is_complex else float
        return np.asarray([tpsa.const_part for tpsa in self.flat], dtype=dtype).reshape(self.shape)

    @const_part.setter
    def const_part(self, value: Scalar | Sequence[Scalar]) -> None:
        """Set constants in place, leaving all other coefficients unchanged."""
        values = np.asarray(value)
        if values.ndim == 0:
            values = np.full(self.shape, values.item())
        elif values.shape != self.shape:
            err_mess = f'Expected shape {self.shape}, got {values.shape}'
            raise ValueError(err_mess)
        scalars = tuple(values.flat)
        if not self.is_complex:
            if any(complex(vv).imag != 0 for vv in scalars):
                err_mess = (
                    'Assigning complex coefficients to a real TpsaTensor. Please '
                    'promote the tensor to complex first.'
                )
                raise ValueError(err_mess)
            scalars = tuple(float(complex(v).real) for v in scalars)
        for tt, scalar in zip(self.flat, scalars, strict=True):
            tt.const_part = scalar

    def get_coefficients_by_index(self, indices, *, method='auto'):
        """Return numeric coefficients with shape tensor.shape + indices.shape."""
        rows = [tt.get_coefficients_by_index(indices, method=method) for tt in self.flat]
        return np.asarray(rows).reshape(self.shape + np.shape(rows[0]))

    def set_coefficients_by_index(self, indices, values, *, method='auto') -> None:
        """Set coefficient blocks in place, broadcasting over the tensor shape."""
        components = self.flat
        indices = components[0]._normalise_coefficient_indices(indices)
        values = np.broadcast_to(np.asarray(values), self.shape + indices.shape)
        rows = values.reshape((self.size,) + indices.shape)
        prepared = [
            tt._prepare_coefficient_write(indices, row, method)
            for tt, row in zip(components, rows, strict=True)
        ]
        for tt, (idx, row) in zip(components, prepared, strict=True):
            tt._write_coefficient_indices(idx, row, method)

    def get_coefficients(self, monomials, *, method='auto'):
        """Read one monomial or a batch from every component."""
        return self.get_coefficients_by_index(
            self.descriptor.monomial_index(monomials), method=method
        )

    def set_coefficients(self, monomials, values, *, method='auto') -> None:
        """Set one monomial or a batch on every component, without TPSA copies."""
        self.set_coefficients_by_index(
            self.descriptor.monomial_index(monomials), values, method=method
        )

    def _get_linear_coefficients(self, start: int, count: int) -> np.ndarray:
        dtype = complex if self.is_complex else float
        values = np.empty((self.size, count), dtype=dtype)
        if count:
            for tt, row in zip(self.flat, values, strict=True):
                tt._read_linear_block(start, row)
        return values.reshape(self.shape + (count,))

    def _set_linear_coefficients(self, start: int, count: int, values) -> None:
        components = self.flat
        values = np.ascontiguousarray(
            np.broadcast_to(components[0]._coerce_coefficients(values), self.shape + (count,))
        ).reshape(self.size, count)
        if not count:
            return
        # Validate all destinations before modifying any of them, including
        # tensors with heterogeneous allocation orders.
        for tt in components:
            tt._validate_linear_write(count)
        for tt, row in zip(components, values, strict=True):
            tt._write_linear_block(start, row)

    @property
    def linear_coefficients(self) -> np.ndarray:
        """Return the first-order variable coefficients of every component."""
        return self._get_linear_coefficients(1, self.num_vars)

    @linear_coefficients.setter
    def linear_coefficients(self, values) -> None:
        self._set_linear_coefficients(1, self.num_vars, values)

    @property
    def linear_param_coefficients(self) -> np.ndarray:
        """Return the first-order parameter coefficients of every component."""
        return self._get_linear_coefficients(1 + self.num_vars, self.num_params)

    @linear_param_coefficients.setter
    def linear_param_coefficients(self, values) -> None:
        self._set_linear_coefficients(1 + self.num_vars, self.num_params, values)

    @property
    def is_complex(self) -> bool:
        """Return whether the tensor contains complex TPSAs."""
        return self._is_complex

    # =======================
    # === TPSA Operations ===
    # =======================

    def to_complex(self) -> TpsaTensor[ComplexTpsa]:
        """Return a tensor where each TPSA is cast as complex."""
        components: list[ComplexTpsa] = []

        for tpsa in self.flat:
            if isinstance(tpsa, ComplexTpsa):
                components.append(tpsa.copy())
            elif isinstance(tpsa, Tpsa):
                components.append(ComplexTpsa.from_tpsa(tpsa))
            else:
                err_mess = f'Unsupported TPSA type: {type(tpsa).__name__}'
                raise TypeError(err_mess)

        # _new_like preserves the container subclass, but the
        # component type changes from TpsaSeriesT to ComplexTpsa.
        return cast(
            'TpsaTensor[ComplexTpsa]',
            self._new_like(cast('Sequence[TpsaSeriesT]', components)),
        )

    def homogeneous(self, degree: int, *, wrt: str | tuple[str, ...] = 'all') -> Self:
        """Select degree componentwise, returning zero for lower-order components."""
        degree = self.flat[0]._validate_degree(degree, self.descriptor.order)
        result = []
        for tpsa in self.flat:
            if degree <= tpsa.truncation_order:
                result.append(tpsa.homogeneous(degree, wrt=wrt))
            else:
                # Validate the direction using the same scalar implementation.
                zero = tpsa.homogeneous(0, wrt=wrt)
                zero = tpsa.copy()
                zero.clear()
                result.append(zero)
        return self._new_like(result)

    def truncate(self, degree: int) -> TpsaTensor[TpsaSeriesT]:
        """Truncate through degree, without increasing any component's order."""
        degree = self.flat[0]._validate_degree(degree, self.descriptor.order)
        return self._new_like(
            [tpsa.truncate(min(degree, tpsa.truncation_order)) for tpsa in self.flat]
        )

    def clear_order(self, degree: int) -> TpsaTensor[TpsaSeriesT]:
        """Remove degree where represented; lower-order components are unchanged copies."""
        degree = self.flat[0]._validate_degree(degree, self.descriptor.order)
        return self._new_like(
            [
                tpsa.clear_order(degree) if degree <= tpsa.truncation_order else tpsa.copy()
                for tpsa in self.flat
            ]
        )

    def partial_derivative(self, *wrt: DerivativeSpec, orders: Sequence[int] | None = None) -> Self:
        """Differentiate every component along the specified directions.

        Each positional argument is a name, 1-based index, unit first-order
        (Complex)Tpsa, or ``(direction, multiplicity)`` pair. Use ``orders=``
        for an explicit full exponent vector.
        """
        parsed = resolve_derivative_orders(self.descriptor, *wrt, orders=orders)
        result: list[Tpsa | ComplexTpsa] = []
        for component in self.flat:
            if not isinstance(component, (Tpsa, ComplexTpsa)):
                err_mess = 'Tensor contains an unsupported TPSA component'
                raise TypeError(err_mess)
            result.append(component._derivative_from_orders(parsed))
        return self._new_like(cast('Sequence[TpsaSeriesT]', result))

    def derivative_tensor(
        self,
        order: int,
        *,
        wrt: DerivativeGroup = 'vars',
        max_components: int | None = 1_000_000,
    ) -> TpsaTensor[TpsaSeriesT]:
        """Append ``order`` derivative axes to the existing tensor shape.

        Each new axis enumerates selected descriptor directions: variables
        first (when ``wrt='vars'`` or ``wrt='all'``), then parameters
        (when ``wrt='params'`` or ``wrt='all'``). Every component
        contains the corresponding repeated/mixed partial derivative, still
        represented as a TPSA.

        A tensor of shape ``(a, b)`` differentiated twice with respect to
        ``n`` selected directions has shape ``(a, b, n, n)``.
        """
        if isinstance(order, bool) or not isinstance(order, Integral) or order < 1:
            err_mess = 'Derivative order must be a positive integer'
            raise ValueError(err_mess)
        if wrt not in ['vars', 'params', 'all']:
            err_mess = (
                "Derivative direction argument 'wrt' has to be one of ['vars', 'params', 'all']."
            )
            raise TypeError(err_mess)
        to_variables = wrt == 'vars' or wrt == 'all'
        to_parameters = wrt == 'params' or wrt == 'all'

        indices = (tuple(range(self.num_vars)) if to_variables else ()) + (
            tuple(range(self.num_vars, self.num_vars + self.num_params)) if to_parameters else ()
        )
        if not indices:
            err_mess = 'Select at least one existing variable or parameter'
            raise ValueError(err_mess)
        if len(indices) != (self.num_vars if to_variables else 0) + (
            self.num_params if to_parameters else 0
        ):
            err_mess = 'Selected derivative directions do not match descriptor lengths'
            raise ValueError(err_mess)

        # The output contains `size * n**order` independently allocated TPSAs.
        # Caching native differentiation does not reduce output storage.
        if max_components is not None:
            if isinstance(max_components, bool) or not isinstance(max_components, Integral):
                err_mess = 'max_components must be a positive integer or None'
                raise TypeError(err_mess)
            if max_components <= 0:
                err_mess = 'max_components must be positive'
                raise ValueError(err_mess)
            component_count = self.size * len(indices) ** int(order)
            if component_count > max_components:
                err_mess = (
                    f'Derivative tensor requires {component_count} TPSA components, '
                    f'exceeding the limit {max_components}. Use partial_derivative() '
                    'or explicitly raise max_components if enough memory is available.'
                )
                raise ValueError(err_mess)

        # The original tensor axes are outermost; derivative axes are appended
        # in lexicographic row-major order, so every mixed partial is present.
        result: list[Tpsa | ComplexTpsa] = []
        for component in self.flat:
            if not isinstance(component, (Tpsa, ComplexTpsa)):
                err_mess = 'Tensor contains an unsupported TPSA component'
                raise TypeError(err_mess)
            # Symmetric derivative axes contain permutation-equivalent mixed
            # partials. Differentiate each multi-index only once per component.
            # Duplicate results must still be copied because TPSAs are mutable.
            cache: dict[tuple[int, ...], Tpsa | ComplexTpsa] = {}
            for positions in product(indices, repeat=int(order)):
                powers = [0] * self.descriptor.monomial_length
                for j in positions:
                    powers[j] += 1
                key = tuple(powers)
                cached = cache.get(key)
                if cached is not None:
                    result.append(cached.copy())
                    continue
                if self.descriptor.is_valid_monomial(key):
                    derivative = component._derivative_from_orders(key)
                elif isinstance(component, ComplexTpsa):
                    derivative = self.descriptor.complex_zero(order=component.truncation_order)
                else:
                    derivative = self.descriptor.zero(order=component.truncation_order)
                cache[key] = derivative
                result.append(derivative)

        shape = self.shape + (len(indices),) * int(order)
        return cast('TpsaTensor[TpsaSeriesT]', TpsaTensor(result, shape=shape, copy=False))

    def evaluate_derivative_tensor(
        self,
        order: int,
        var_values: Nested[Scalar] | None = None,
        *,
        param_values: Nested[Scalar] | None = None,
        wrt: DerivativeGroup = 'vars',
        max_components: int | None = 1_000_000,
    ) -> np.ndarray:
        """Evaluate the derivative tensor; batch axes precede output and derivative axes.

        At the origin, use alpha! times the coefficient of each monomial alpha.
        Each distinct mixed derivative is read just once per output component,
        using bulk native coefficient indices. No differentiated TPSAs are allocated.
        Elsewhere, use the symbolic derivative tensor and numerical evaluation.
        """
        from ._evaluation import _values

        if isinstance(order, (bool, np.bool_)) or not isinstance(order, Integral) or order < 1:
            message = 'Derivative order must be a positive integer'
            raise ValueError(message)
        if wrt not in ('vars', 'params', 'all'):
            message = "wrt must be 'vars', 'params', or 'all'"
            raise ValueError(message)
        order = int(order)
        indices = (tuple(range(self.num_vars)) if wrt in ('vars', 'all') else ()) + (
            tuple(range(self.num_vars, self.num_vars + self.num_params))
            if wrt in ('params', 'all')
            else ()
        )
        variables = _values(var_values, self.num_vars, 'variable')
        parameters = _values(param_values, self.num_params, 'parameter')
        batch_shape = np.broadcast_shapes(variables.shape[:-1], parameters.shape[:-1])
        n = len(indices)
        shape = self.shape + (n,) * order
        count = self.size * n**order
        if max_components is not None:
            if isinstance(max_components, (bool, np.bool_)) or not isinstance(
                max_components, Integral
            ):
                message = 'max_components must be a positive integer or None'
                raise TypeError(message)
            if max_components <= 0 or count > max_components:
                message = (
                    f'Derivative tensor requires {count} components; limit is {max_components}'
                )
                raise ValueError(message)
        dtype = np.complex128 if self.is_complex else np.float64
        if n == 0 or 0 in batch_shape:
            return np.empty(batch_shape + shape, dtype=dtype)
        if np.any(variables != 0) or np.any(parameters != 0):
            return self.derivative_tensor(order, wrt=wrt, max_components=max_components).evaluate(
                variables, parameters
            )
        # Keep the existing efficient contiguous first-order coefficient path.
        if order == 1:
            first = indices[0] + 1
            values = self._get_linear_coefficients(first, n)
            return np.broadcast_to(values, batch_shape + shape).copy()

        values = np.zeros((self.size, n**order), dtype=dtype)
        if order > self.descriptor.order:
            return np.broadcast_to(values.reshape(shape), batch_shape + shape).copy()
        # Construct each distinct monomial once, plus an inverse mapping to
        # the ordered Cartesian product of differentiation directions.
        monomials = {}
        positions_by_monomial = []
        for positions in product(indices, repeat=order):
            powers = [0] * self.descriptor.monomial_length
            for j in positions:
                powers[j] += 1
            key = tuple(powers)
            positions_by_monomial.append(monomials.setdefault(key, len(monomials)))
        inverse = np.asarray(positions_by_monomial, dtype=np.intp)
        valid = [(key, i) for key, i in monomials.items() if self.descriptor.is_valid_monomial(key)]
        if valid:
            exponents, slots = zip(*valid, strict=True)
            native_indices = self.descriptor.monomial_index(exponents)
            factors = np.asarray(
                [prod(factorial(p) for p in key) for key in exponents], dtype=float
            )
            unique = np.zeros((self.size, len(monomials)), dtype=dtype)
            for i, component in enumerate(self.flat):
                if component.truncation_order >= order:
                    unique[i, list(slots)] = (
                        component.get_coefficients_by_index(native_indices) * factors
                    )
            values = unique[:, inverse]
        return np.broadcast_to(values.reshape(shape), batch_shape + shape).copy()

    def evaluate(
        self,
        var_values: Nested[Scalar] | None = None,
        param_values: Nested[Scalar] | None = None,
    ) -> np.ndarray:
        """Evaluate all components at one or more numerical points.

        Inputs have shapes ``(..., num_vars)`` and ``(..., num_params)``;
        their last axes follow descriptor order. The leading axes broadcast
        according to NumPy rules. Omitted groups are set to zero. The result
        has shape ``broadcast_shape + self.shape``; a single point therefore
        retains the original tensor shape. The result is a new numeric array.

        Complex inputs with nonzero imaginary parts temporarily promote a real
        tensor, with a warning. The original tensor and its views are unchanged.
        Each point and component block uses MAD-NG's existing protected
        evaluation routine, writing directly into the NumPy result buffer.

        Examples
        --------
        >>> d = Descriptor(('x', 'p'), order=4, param_names=('k',), param_order=2)
        >>> x, p = d.vars()
        >>> k = d.param('k')
        >>> t = TpsaTensor([x + k, x * p])
        >>> t.evaluate([[1, 2], [3, 4]], [5])
        array([[ 6.,  2.],
               [ 8., 12.]])
        """
        from ._evaluation import evaluate

        return evaluate(self, var_values, param_values)

    def __pow__(self, other):
        """Experimental composition with a map; prefer the compose function."""
        from .composition import compose
        from .map import TpsaMap

        if not isinstance(other, TpsaMap):
            return NotImplemented
        return compose(self, other)

    def change_basis(
        self,
        transformations: Mapping[str, BasisTransformation],
        *,
        names: Mapping[str, str] | None = None,
        full_order: bool = False,
    ) -> TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa]:
        """Simultaneously re-express all components in new coordinates.

        Each mapping entry defines an old coordinate as a callable of new
        coordinates. Required argument names are interpreted as coordinate
        names. A defaulted argument receives a coordinate if its name exists
        in the new descriptor; otherwise its default is used. Untransformed
        coordinates retain their names and identity substitutions.

        A transformed slot inherits its original variable/parameter status,
        position and exponent cap. Its new name is inferred if precisely one
        required argument is not an untransformed coordinate. Otherwise pass
        ``names={old_name: new_name}`` for that slot. Names must be unique;
        variadic callables are not supported. The number of coordinates and
        descriptor order limits are unchanged. Callables receive independent
        full-order real TPSAs and may return real or complex TPSAs on the new
        descriptor, or numerical scalars. Complex results promote the tensor.

        The output has the same shape and concrete built-in container type,
        with independent coefficient allocations for every logical slot, even
        for views, repeated references, or an empty transformation. Descriptors
        may be interned. By default each output retains the corresponding input's
        active truncation order. Set ``full_order=True`` to compute to descriptor
        order, treating the stored inputs as exact polynomials. Previously discarded
        coefficients cannot be recovered. An empty transformation is equivalent to
        ``copy()`` by default; with ``full_order=True`` it also expands allocations.

        This is a substitution of inputs, not a conjugation of maps or a
        transformation of vector components. Invertibility and symplecticity
        are not checked. Nonzero constant terms can make unknown higher-order
        input terms contribute at lower order; only the stored polynomial is
        transformed. Mixing coordinates with different caps can likewise lose
        terms under the inherited truncation rules.

        Examples
        --------
        >>> d = Descriptor(('x', 'y'), order=4)
        >>> x, y = d.vars()
        >>> t = TpsaTensor([x**2, x*y])
        >>> new_t = t.change_basis(
        ...     {'x': lambda u, v: u + v, 'y': lambda u, v: u - v},
        ...     names={'x': 'u', 'y': 'v'},
        ... )
        """
        from ._basis import change_basis

        return change_basis(self, transformations, names=names, full_order=full_order)

    def substitute(
        self,
        var_subs: SubstitutionGroup | None = None,
        param_subs: SubstitutionGroup | None = None,
        /,
        *,
        full_order: bool = False,
        **substitutions: Scalar | TpsaSeries,
    ) -> TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa]:
        """Simultaneously substitute variables and parameters.

        Pass positional substitutions for all variables and/or parameters,
        in descriptor order, or keyword substitutions for individual names.
        A scalar or TPSA is broadcast to the entire corresponding group.
        A sequence or one-dimensional array must contain one entry per name.
        None and unspecified names retain their identity.
        Scalars are interpreted as constant polynomials.
        Positional and named substitutions cannot be combined.

        Each output retains its outer component's active truncation order by default.
        With ``full_order=True``, compute to the common descriptor's order instead.
        Substitution expressions are treated as stored polynomials, as in ``compose``.
        The name ``full_order`` is reserved; use positional substitutions for a
        coordinate with that name.
        """
        if not isinstance(full_order, (bool, np.bool_)):
            err_mess = 'full_order must be a boolean; use positional substitutions for that name'
            raise TypeError(err_mess)
        if substitutions and (var_subs is not None or param_subs is not None):
            err_mess = 'Cannot combine positional and named substitutions'
            raise TypeError(err_mess)

        descriptor = self.descriptor
        for values, names, group in (
            (var_subs, descriptor.var_names, 'variables'),
            (param_subs, descriptor.param_names, 'parameters'),
        ):
            if values is None:
                continue
            if isinstance(values, (str, bytes, bytearray)):
                err_mess = f'Invalid substitution for {group}: expected scalar, TPSA or sequence'
                raise TypeError(err_mess)
            if isinstance(values, np.ndarray):
                if values.ndim != 1:
                    err_mess = f'Substitution array for {group} must be one-dimensional'
                    raise ValueError(err_mess)
                values = values.tolist()
            if isinstance(values, (Tpsa, ComplexTpsa)):
                substitutions.update(dict.fromkeys(names, values))
            elif isinstance(values, Sequence):
                if len(values) != len(names):
                    err_mess = f'Expected {len(names)} substitutions for {group}, got {len(values)}'
                    raise ValueError(err_mess)
                substitutions.update(zip(names, values, strict=True))
            else:
                substitutions.update(dict.fromkeys(names, values))

        return self._substitute_named(substitutions, full_order=full_order)

    def _substitute_named(
        self, substitutions: Mapping[str, Scalar | TpsaSeries], *, full_order: bool = False
    ) -> TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa]:
        """Apply named substitutions after the public argument normalisation."""
        descriptor = self.descriptor
        if not substitutions:
            return cast(
                'TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa]',
                self.change_descriptor(descriptor, truncation_order=descriptor.order)
                if full_order
                else self.copy(),
            )

        names = (*descriptor.var_names, *descriptor.param_names)
        unknown = substitutions.keys() - set(names)
        if unknown:
            err_mess = f'Unknown variables or parameters: {sorted(unknown)}'
            raise KeyError(err_mess)

        # Determine the common descriptor.
        for value in substitutions.values():
            if isinstance(value, (Tpsa, ComplexTpsa)):
                if set(value.descriptor.var_names) != set(descriptor.var_names):
                    err_mess = 'Incompatible descriptor variables'
                    raise ValueError(err_mess)
                descriptor = descriptor.union(value.descriptor)

        # Construct the full substitution array, including parameters.
        components: list[TpsaSeries] = []
        names = (*descriptor.var_names, *descriptor.param_names)
        identities = (*descriptor.vars(), *descriptor.params())
        for name, identity in zip(names, identities, strict=True):
            value = substitutions.get(name, identity)
            if isinstance(value, (Tpsa, ComplexTpsa)):
                if value.descriptor is not descriptor:
                    value = value.change_descriptor(descriptor)
            else:
                value = descriptor.constant(value)
            components.append(value)

        # Align descriptors and promote to complex if necessary.
        left, right, _ = _align_descriptors(
            self,
            TpsaTensor(components, copy=False),
            allow_var_reordering=True,
        )

        return left._compose_native(right.size, right.pointer_array, full_order=full_order)

    def _compose_native(
        self, nb: int, mb: ffi.CData, *, full_order: bool = False
    ) -> TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa]:
        """Compose stored polynomials in homogeneous output-order batches."""
        zero = self.descriptor.complex_zero if self.is_complex else self.descriptor.zero
        sources = self.flat
        orders = [
            self.descriptor.order if full_order else source.truncation_order for source in sources
        ]
        result = [zero(order=order) for order in orders]
        groups: dict[int, list[int]] = {}
        for i, order in enumerate(orders):
            groups.setdefault(order, []).append(i)

        # Keep all outer coefficients, even when the substitution has constants.
        # Only the target algebra is truncated; products cannot regain total
        # degree once discarded, since every exponent is nonnegative.
        if self.is_complex:
            protected = lib.madng_ctpsa_protected_map_binary_call
            native = lib.mad_ctpsa_compose
        else:
            protected = lib.madng_tpsa_protected_map_binary_call
            native = lib.mad_tpsa_compose
        for order, indices in groups.items():
            if order == 0 and not full_order:
                # An order-zero outer polynomial is exactly constant.
                for i in indices:
                    result[i].const_part = sources[i].const_part
                continue
            # The first input must have the highest represented degree for
            # native required-monomial traversal on older GTPSA revisions.
            indices.sort(key=lambda i: sources[i].degree, reverse=True)
            count = len(indices)
            ma = ffi.new('void*[]', [sources[i].ptr for i in indices])
            mc = ffi.new('void*[]', [result[i].ptr for i in indices])
            # Older GTPSA scans abs(na) instead of nb pointers for aliasing.
            padded = ffi.new('void*[]', [*mb, *([ffi.NULL] * (count - nb))]) if count > nb else mb
            status = protected(native, -count, ma, nb, padded, mc)
            if status:
                sources[indices[0]]._raise_mad_error()
        return cast(
            'TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa]',
            self._new_like(cast('Sequence[TpsaSeriesT]', result)),
        )

    # ========================
    # === Numpy Operations ===
    # ========================

    def to_nparray(self):
        """Return an independent object array containing shared scalar TPSAs.

        Assigning an array element does not replace a tensor slot. Mutating a
        TPSA held in the array does affect its other aliases. Use
        ``tensor.copy().to_nparray()`` for independent polynomial coefficients.
        """
        return np.reshape(self.flat, self.shape)

    def transpose(self, *axes: int) -> TpsaTensor[TpsaSeriesT]:
        """Return a zero-copy permuted view; no TPSA coefficients are copied."""
        if not axes:
            axes = tuple(reversed(range(self.rank)))
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        if len(axes) != self.rank or any(
            not -self.rank <= index(axis) < self.rank for axis in axes
        ):
            error_message = 'axes must be a permutation of tensor dimensions'
            raise ValueError(error_message)
        normalized = tuple(index(axis) % self.rank for axis in axes)
        if set(normalized) != set(range(self.rank)):
            error_message = 'axes must be a permutation of tensor dimensions'
            raise ValueError(error_message)
        return self._view(
            self._offset,
            tuple(self.shape[i] for i in normalized),
            tuple(self._strides[i] for i in normalized),
        )

    def swapaxes(self, axis1: int, axis2: int) -> TpsaTensor[TpsaSeriesT]:
        """Swap two axes without copying components."""
        axes = list(range(self.rank))
        a, b = index(axis1), index(axis2)
        if not -self.rank <= a < self.rank or not -self.rank <= b < self.rank:
            error_message = 'axis out of bounds'
            raise ValueError(error_message)
        a, b = a % self.rank, b % self.rank
        axes[a], axes[b] = axes[b], axes[a]
        return self.transpose(*axes)

    @staticmethod
    def _contract_einsum(
        expression: str, *operands: TpsaTensor[TpsaSeriesT] | np.ndarray
    ) -> TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa] | Tpsa | ComplexTpsa:
        """Contract TPSA and numeric operands using explicit Einstein indices.

        Supports ASCII single-letter subscripts, repeated labels and explicit
        ``->`` output; ellipsis and NumPy's advanced broadcasting are omitted.
        """
        if '...' in expression or '->' not in expression:
            error_message = 'Use explicit einsum indices without ellipsis'
            raise ValueError(error_message)
        source, target = expression.replace(' ', '').split('->', 1)
        inputs = source.split(',')
        if len(inputs) != len(operands):
            error_message = 'Number of operands does not match einsum expression'
            raise ValueError(error_message)
        if any(not isinstance(op, (TpsaTensor, np.ndarray)) for op in operands):
            error_message = 'Operands must be TpsaTensor or numeric ndarray'
            raise TypeError(error_message)
        if any(any(letter not in ascii_letters for letter in part) for part in (*inputs, target)):
            error_message = 'Only ASCII einsum labels are supported'
            raise ValueError(error_message)
        if len(set(target)) != len(target):
            error_message = 'Output indices must be unique'
            raise ValueError(error_message)

        first = next((op for op in operands if isinstance(op, TpsaTensor)), None)
        if first is None:
            error_message = 'At least one operand must be a TpsaTensor'
            raise TypeError(error_message)
        descriptor = first.descriptor
        numeric = any(isinstance(op, np.ndarray) and np.iscomplexobj(op) for op in operands)
        complex_needed = numeric or any(
            isinstance(op, TpsaTensor) and op.is_complex for op in operands
        )
        compatible: list[TpsaTensor[TpsaSeriesT] | np.ndarray] = []
        for op in operands:
            if isinstance(op, TpsaTensor):
                if op.descriptor.var_names != descriptor.var_names:
                    error_message = 'Incompatible variable order in einsum operands'
                    raise ValueError(error_message)
                descriptor = descriptor.union(op.descriptor)
        for op in operands:
            if isinstance(op, TpsaTensor) and op.descriptor is not descriptor:
                op = op.change_descriptor(descriptor)
            compatible.append(op)

        sizes: dict[str, int] = {}
        for labels, op in zip(inputs, compatible, strict=True):
            shape = op.shape
            if len(labels) != len(shape):
                error_message = 'Einsum indices do not match operand rank'
                raise ValueError(error_message)
            for label, length in zip(labels, shape, strict=True):
                if label in sizes and sizes[label] != length:
                    error_message = f'Incompatible dimensions for index {label}'
                    raise ValueError(error_message)
                sizes[label] = length
        if any(label not in sizes for label in target):
            error_message = 'Output contains an undefined index'
            raise ValueError(error_message)
        reduced = tuple(label for label in sizes if label not in target)
        output_shape = tuple(sizes[label] for label in target)
        output: list[Tpsa | ComplexTpsa] = []
        for out_idx in product(*(range(length) for length in output_shape)):
            current = dict(zip(target, out_idx, strict=True))
            total = descriptor.complex_zero() if complex_needed else descriptor.zero()
            for contraction_idx in product(*(range(sizes[label]) for label in reduced)):
                current.update(zip(reduced, contraction_idx, strict=True))
                # Numeric ndarray elements and TPSA components have disparate
                # multiplication overloads; the accumulator is dynamically typed.
                term: Any = 1.0
                for labels, op in zip(inputs, compatible, strict=True):
                    idx = tuple(current[label] for label in labels)
                    factor: Any = op[idx]
                    term = term * factor
                total = total + term
            output.append(total)
        if not output_shape:
            return output[0]
        return TpsaTensor(output, shape=output_shape, copy=False)

    @staticmethod
    def einsum(
        expression: str, *operands: TpsaTensor[Any] | np.ndarray
    ) -> TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa] | Tpsa | ComplexTpsa:
        """Perform an explicit Einstein contraction over TPSA-valued arrays."""
        return TpsaTensor._contract_einsum(expression, *operands)

    def tensordot(
        self,
        other: TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa] | np.ndarray,
        axes: int | tuple[Sequence[int], Sequence[int]] = 2,
    ) -> TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa] | Tpsa | ComplexTpsa:
        """Contract the supplied axes following NumPy tensordot conventions."""
        if isinstance(axes, int):
            n = axes
            if not 0 <= n <= min(self.rank, len(other.shape)):
                error_message = 'Invalid contraction rank'
                raise ValueError(error_message)
            left_axes = tuple(range(self.rank - n, self.rank))
            right_axes = tuple(range(n))
        else:
            left_axes, right_axes = tuple(axes[0]), tuple(axes[1])
        if any(not -self.rank <= index(a) < self.rank for a in left_axes) or any(
            not -len(other.shape) <= index(a) < len(other.shape) for a in right_axes
        ):
            error_message = 'Contraction axis out of bounds'
            raise ValueError(error_message)
        left_axes = tuple(index(a) % self.rank for a in left_axes)
        right_axes = tuple(index(a) % len(other.shape) for a in right_axes)
        if (
            len(left_axes) != len(right_axes)
            or len(set(left_axes)) != len(left_axes)
            or len(set(right_axes)) != len(right_axes)
        ):
            error_message = 'Invalid contraction axes'
            raise ValueError(error_message)
        letters = iter(ascii_letters)
        a = [next(letters) for _ in range(self.rank)]
        b = [next(letters) for _ in range(len(other.shape))]
        for i, j in zip(left_axes, right_axes, strict=True):
            b[j] = a[i]
        out = [v for i, v in enumerate(a) if i not in left_axes]
        out += [v for i, v in enumerate(b) if i not in right_axes]
        return self.einsum(f'{"".join(a)},{"".join(b)}->{"".join(out)}', self, other)

    def inner(
        self, other: TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa] | np.ndarray
    ) -> TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa] | Tpsa | ComplexTpsa:
        """Contract the last axis of each operand (NumPy ``inner``)."""
        return self.tensordot(other, axes=([-1], [-1]))

    def trace(
        self, *, axis1: int = 0, axis2: int = 1
    ) -> TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa] | Tpsa | ComplexTpsa:
        """Sum the diagonal over two axes."""
        if self.rank < 2:
            error_message = 'trace requires a tensor of rank at least two'
            raise ValueError(error_message)
        if not -self.rank <= index(axis1) < self.rank or not -self.rank <= index(axis2) < self.rank:
            error_message = 'trace axis out of bounds'
            raise ValueError(error_message)
        a, b = index(axis1) % self.rank, index(axis2) % self.rank
        if a == b:
            error_message = 'trace axes must differ'
            raise ValueError(error_message)
        letters = list(ascii_letters[: self.rank])
        letters[b] = letters[a]
        output = ''.join(letters[i] for i in range(self.rank) if i not in (a, b))
        return self.einsum(f'{"".join(letters)}->{output}', self)

    def __matmul__(
        self,
        other: TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa] | np.ndarray,
    ) -> TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa] | Tpsa | ComplexTpsa:
        """NumPy-style matrix multiplication, *not* map composition."""
        if self.rank < 1 or len(other.shape) < 1:
            return NotImplemented
        axes = ([-1], [-1] if len(other.shape) == 1 else [-2])
        # tensordot preserves the remaining axes. For batch matmul this differs
        # from NumPy broadcast semantics: reject stacked operands for now.
        if self.rank > 2 or len(other.shape) > 2:
            error_message = 'Batched matmul is not yet supported; use einsum'
            raise NotImplementedError(error_message)
        return self.tensordot(other, axes=axes)

    def matmul(
        self, other: TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa] | np.ndarray
    ) -> TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa] | Tpsa | ComplexTpsa:
        """Multiply rank-one/rank-two tensor arrays, identically to ``@``."""
        return self.__matmul__(other)

    def __rmatmul__(
        self, other: np.ndarray
    ) -> TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa] | Tpsa | ComplexTpsa:
        """Matrix-multiply a numeric ndarray with a TPSA tensor."""
        if not isinstance(other, np.ndarray):
            return NotImplemented
        if other.ndim not in (1, 2) or self.rank not in (1, 2):
            error_message = 'Batched matmul is not yet supported'
            raise NotImplementedError(error_message)
        return TpsaTensor.einsum(
            'ij,jk->ik'
            if other.ndim == self.rank == 2
            else (
                'i,i->'
                if other.ndim == self.rank == 1
                else ('i,ij->j' if other.ndim == 1 else 'ij,j->i')
            ),
            other,
            self,
        )

    # =============================
    # === Arithmetic Operations ===
    # =============================

    def __eq__(self, other: object) -> bool:
        """Compare to another tensor; True if all TPSAs, shape, and the descriptor are equal."""
        if not isinstance(other, TpsaTensor):
            return False
        if self.descriptor != other.descriptor:
            return False
        if self.shape != other.shape:
            return False
        return all(tt1 == tt2 for tt1, tt2 in zip(self.flat, other.flat, strict=True))

    def __neg__(self) -> Self:
        """Negate every component and preserve the container type."""
        components = [-cast('TpsaSeries', tpsa) for tpsa in self.flat]
        return self._new_like(cast('Sequence[TpsaSeriesT]', components))

    def _elementwise(
        self, other: object, operation: str, *, reverse: bool = False
    ) -> TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa]:
        """Implement consistent descriptor alignment for elementwise arithmetic."""
        left: TpsaTensor[Any] = self
        right: object = other
        if isinstance(other, np.ndarray):
            if other.shape != self.shape:
                error_message = 'Numeric array must have matching tensor shape'
                raise ValueError(error_message)
            # Numeric entries are independent of descriptor variables.
            right = TpsaTensor(
                [self.descriptor.constant(value) for value in other.flat],
                shape=self.shape,
            )
        if isinstance(right, TpsaTensor):
            if right.shape != self.shape:
                error_message = 'Tensor operands must have the same shape'
                raise ValueError(error_message)
            left, right, _ = _align_descriptors(self, right)
            operands = right.flat
        elif isinstance(right, (Tpsa, ComplexTpsa)):
            left, right, _ = _align_descriptors(self, right)
            operands = (right,) * self.size
        elif isinstance(right, (SupportsFloat, SupportsComplex)):
            operands = (right,) * self.size
        else:
            return NotImplemented
        # SeriesT is bounded by _TpsaBase; arithmetic specialises in Tpsa and
        # ComplexTpsa. Dynamic intermediate operands bridge those overloads.
        typed_operands = cast('tuple[Any, ...]', tuple(operands))
        left_components = cast('tuple[Any, ...]', left.flat)
        if operation == 'add':
            components = [
                b + a if reverse else a + b
                for a, b in zip(left_components, typed_operands, strict=True)
            ]
        elif operation == 'sub':
            components = [
                b - a if reverse else a - b
                for a, b in zip(left_components, typed_operands, strict=True)
            ]
        elif operation == 'mul':
            components = [a * b for a, b in zip(left_components, typed_operands, strict=True)]
        else:
            error_message = 'Unsupported arithmetic operation'
            raise ValueError(error_message)
        return cast('TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa]', left._new_like(components))

    def __add__(self, other: object) -> TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa]:
        """Add TPSAs componentwise after label-compatible descriptor alignment."""
        return self._elementwise(other, 'add')

    __radd__ = __add__

    def __sub__(self, other: object) -> TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa]:
        """Subtract TPSAs componentwise."""
        return self._elementwise(other, 'sub')

    def __rsub__(self, other: object) -> TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa]:
        """Subtract tensor components from the other operand."""
        return self._elementwise(other, 'sub', reverse=True)

    def __mul__(self, other: object) -> TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa]:
        """Multiply by a numeric or TPSA scalar, not a tensor."""
        # if isinstance(other, (TpsaTensor, np.ndarray)):
        #     return NotImplemented
        return self._elementwise(other, 'mul')

    __rmul__ = __mul__

    def __truediv__(self, other: Scalar) -> TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa]:
        """Divide tensor components by a numeric scalar."""
        if not isinstance(other, (SupportsFloat, SupportsComplex)):
            return NotImplemented
        components = cast('tuple[Any, ...]', self.flat)
        return cast(
            'TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa]',
            self._new_like([tpsa / other for tpsa in components]),
        )
