"""Wrapper for vector collections of TPSAs.

The TpsaVector class is a narrowed-down version of the TpsaTensor. Each
instance has exactly N internal TPSAs with N the dimensionality of the
underlying phase-space, represented as a vector (rank-1 tensor). This class
specialises into a TpsaVectorField (constructed from a scalar field f as
F = -S grad(f)) or a TpsaMap (after Lie-exponentiation M = exp(-:f:)).
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, SupportsComplex, SupportsFloat, cast, overload

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Any, Self

    from ._typing import (
        ArraySequence,
        DerivativeGroup,
        MapSeriesT,
        Scalar,
        SubstitutionGroup,
        TpsaSeries,
    )
    from .map import TpsaMap
    from .tpsa import Tpsa

from collections.abc import Sequence

import numpy as np

from ._cffi import ffi, lib
from ._poisson import normalise_pair_factors
from ._typing import TpsaSeriesT
from .complex_tpsa import ComplexTpsa
from .descriptor import Descriptor
from .tensor import TpsaTensor, _align_descriptors
from .tpsa import Tpsa


class TpsaVector(TpsaTensor[TpsaSeriesT]):
    """A vector of TPSA-valued functions.

    Contains one TPSA component per descriptor variable, sharing a
    common descriptor. This is merely the geometric structure. Via
    its subclasses, the vector may represent a coordinate function
    (TpsaMap) or a vector field (TpsaVectorField).

    Scalar values represent constant polynomials, and unspecified
    components are zero.

    This class provides the common functionality for coordinate maps
    and vector fields, without assigning either interpretation to
    the components.

    Ownership follows TpsaTensor: construction copies external components
    by default; copy=False shares them. Named access and assignment operate
    on the actual stored allocation. Basic views share coefficients.

    Examples
    --------
    >>> d = Descriptor(var_names=('x', 'px'), order=4)
    >>> x, px = d.vars()
    >>> V = TpsaVector(d)               # (0, 0)
    >>> V = TpsaVector([x, 0.2])        # (x, 0.2)
    >>> V = TpsaVector(d, x=0.1)        # (0.1, 0)

    See Also
    --------
    TpsaMap : Finite coordinate transformations.
    TpsaVectorField : Vector fields on phase space.
    """

    __slots__ = ('_component_names',)
    _component_names: tuple[str, ...]

    # ===================================
    # === Construction and Access API ===
    # ===================================

    @staticmethod
    def _scalar_component(
        descriptor: Descriptor,
        index: int | str,  # noqa: ARG004
        value: Scalar,
    ) -> Tpsa | ComplexTpsa:
        """Distinguish default behaviour for TpsaMap (identity) and TpsaVector (zero)."""
        return descriptor.constant(value)

    @overload
    def __init__(
        self,
        descriptor: Descriptor,
        /,
        *,
        copy: bool = True,
        **named_components: Scalar | TpsaSeriesT,
    ) -> None: ...
    @overload
    def __init__(
        self,
        components: ArraySequence[Scalar | TpsaSeriesT],
        descriptor: Descriptor | None = None,
        *,
        copy: bool = True,
    ) -> None: ...
    @overload
    def __init__(
        self,
        *,
        descriptor: Descriptor | None = None,
        copy: bool = True,
        **named_components: Scalar | TpsaSeriesT,
    ) -> None: ...

    def __init__(
        self,
        components: Descriptor | ArraySequence[Scalar | TpsaSeriesT] | None = None,
        descriptor: Descriptor | None = None,
        *,
        copy: bool = True,
        **named_components: Scalar | TpsaSeriesT,
    ) -> None:
        """Construct a TPSA vector from its components.

        A vector contains one TPSA component per descriptor variable.
        Components can be supplied as an ordered sequence or as named
        keyword arguments.

        Components may be TPSAs or numerical scalars. The interpretation
        of scalar values and unspecified components depends on the class;
        see the corresponding class docstring.

        Parameters
        ----------
        components : Descriptor or sequence of TPSAs or scalars, optional
            Components of the vector, ordered according to the descriptor
            variables.

            Alternatively, pass a `Descriptor` to construct the default
            vector for the class. If omitted, components can be supplied
            as named keyword arguments.

        descriptor : Descriptor, optional
            Descriptor defining the variables, parameters, and truncation
            order. If omitted, it is inferred from the supplied TPSA
            components.

        **named_components : TPSA or scalar
            Named vector components, using descriptor variable labels as
            keywords. Each value can be a TPSA or a numerical scalar.

            Components not explicitly provided are initialised according
            to the class's default convention.

            A descriptor must be supplied explicitly if all provided
            components are scalars.

        Examples
        --------
        Construct a vector from TPSA components:

        >>> from madng_tpsa import Descriptor, TpsaVector
        >>> d = Descriptor(
        ...     var_names=('x', 'px', 'y', 'py'),
        ...     param_names=('k',),
        ...     order=4,
        ... )
        >>> x, px, y, py = d.vars()
        >>> k = d.param('k')
        >>> V = TpsaVector([x, px + k * x**2, y, py - k * y**2])

        Provide components by name:

        >>> V = TpsaVector(px=px + k * x**2, py=py - k * y**2)

        The same constructor syntax is supported by `TpsaMap` and
        `TpsaVectorField`, with their respective scalar conventions.

        See Also
        --------
        TpsaMap : Coordinate maps, with identity-coordinate defaults.
        TpsaVectorField : Vector fields, with zero-component defaults.
        """
        # Interpret the positional arguments
        if isinstance(components, Descriptor):
            if descriptor is not None:
                err_mess = 'Descriptor specified twice'
                raise ValueError(err_mess)
            descriptor = components
            components = None
        if components is not None:
            if named_components:
                err_mess = 'Cannot mix positional components with named components'
                raise TypeError(err_mess)
            if not isinstance(components, Sequence | np.ndarray):
                err_mess = 'Components must be a sequence or a Descriptor'
                raise TypeError(err_mess)
            if any(isinstance(tt, Sequence | np.ndarray) for tt in components):
                err_mess = 'Nested components require TpsaTensor'
                raise ValueError(err_mess)
            components = list(components)

        # Determine the descriptor
        values = components if components is not None else named_components.values()
        for value in values:
            if not isinstance(value, (Tpsa, ComplexTpsa)):
                continue
            if descriptor is None:
                descriptor = value.descriptor
        if descriptor is None:
            err_mess = 'Cannot infer the descriptor. Provide it explicitly.'
            raise ValueError(err_mess)

        # Convert positional components
        names = tuple(descriptor.var_names)
        if components is not None:
            if len(components) != len(names):
                err_mess = f'Expected {len(names)} components, got {len(components)}'
                raise ValueError(err_mess)
            named_components.update(dict(zip(names, components, strict=True)))

        # Validate coordinate names
        unknown = named_components.keys() - names
        if unknown:
            err_mess = f'Unknown components: {sorted(unknown)}'
            raise ValueError(err_mess)

        # Construct components
        coords = []
        # Promote real inputs only once; do not copy fresh defaults.
        complex_needed = any(
            isinstance(value, ComplexTpsa)
            or (not isinstance(value, (Tpsa, SupportsFloat)) and isinstance(value, SupportsComplex))
            for value in named_components.values()
        )
        for nn in names:
            value = named_components.get(nn, 0.0)
            if isinstance(value, (Tpsa, ComplexTpsa)):
                if complex_needed and isinstance(value, Tpsa):
                    coords.append(ComplexTpsa.from_tpsa(value))
                else:
                    coords.append(value.copy() if copy else value)
            elif isinstance(value, (SupportsFloat, SupportsComplex)):
                coords.append(self._scalar_component(descriptor, nn, value))
            else:
                err_mess = 'All arguments must be Tpsa, ComplexTpsa, or Scalar'
                raise TypeError(err_mess)

        super().__init__(
            components=cast('Sequence[TpsaSeriesT]', coords),
            shape=(descriptor.num_vars,),
            copy=False,
        )
        self._component_names = names

    def _new_like(self, components: Sequence[TpsaSeriesT]) -> Self:
        return type(self)(components, copy=False)

    @classmethod
    def _parse_dict(
        cls, dct: dict[str, Any]
    ) -> tuple[Descriptor, tuple[int], Sequence[TpsaSeries]]:
        """Parse and validate a dict representing the map."""
        descriptor, shape, tpsa_flat = super()._parse_dict(dct)
        if len(shape) != 1:
            err_mess = 'A TpsaVector always has to be rank 1!'
            raise ValueError(err_mess)
        return descriptor, shape, tpsa_flat

    @classmethod
    def from_dict(cls, dct: dict[str, Any]) -> Self:
        """Restore independent coefficients without modifying the input dictionary."""
        _, _, tpsa_flat = cls._parse_dict(dct)
        return cls(tpsa_flat, copy=False)

    def change_descriptor(
        self,
        descriptor: Descriptor,
        *,
        var_name_map: Mapping[str, str] | None = None,
        param_name_map: Mapping[str, str] | None = None,
        truncate: bool = False,
        truncation_order: int | None = None,
    ) -> Self:
        """Convert a full vector, including its output-coordinate ordering."""
        rename = var_name_map or {}
        output_names = tuple(rename.get(name, name) for name in self.component_names)
        if len(set(output_names)) != len(output_names) or set(output_names) != set(
            descriptor.var_names
        ):
            err_mess = (
                'Target variables must match the map outputs. '
                'Use extend_descriptor() to add new variables.'
            )
            raise ValueError(err_mess)
        converted = {
            rename.get(name, name): component.change_descriptor(
                descriptor,
                var_name_map=var_name_map,
                param_name_map=param_name_map,
                truncate=truncate,
                truncation_order=truncation_order,
            )
            for name, component in self.named_components.items()
        }
        return self._new_like([converted[name] for name in descriptor.var_names])

    def extend_descriptor(self, descriptor: Descriptor, *, merge: bool = False) -> Self:
        """Extend a vector, inserting identity components (TpsaMap) or constants (TpsaVectorField).

        If merge is False, target descriptor must contain every existing
        variable and parameter.

        If merge is True, first form a union, preserving the
        requested descriptor's coordinate ordering.
        """
        if merge:
            descriptor = descriptor.union(self.descriptor)
        if not set(self.descriptor.var_names) <= set(descriptor.var_names):
            err_mess = 'Target descriptor must contain all original variables'
            raise ValueError(err_mess)
        if not set(self.descriptor.param_names) <= set(descriptor.param_names):
            err_mess = 'Target descriptor must contain all original parameters'
            raise ValueError(err_mess)
        converted = {
            name: component.change_descriptor(descriptor)
            for name, component in self.named_components.items()
        }
        components = [
            converted[name]
            if name in converted
            else self._scalar_component(descriptor, name, 0j if self.is_complex else 0.0)
            for name in descriptor.var_names
        ]
        return self._new_like(cast('Sequence[TpsaSeriesT]', components))

    def __getattr__(self, name: str) -> TpsaSeriesT:
        """Return the actual mutable coordinate TPSA, not a copy."""
        try:
            names = object.__getattribute__(self, '_component_names')
            i = names.index(name)
            return object.__getattribute__(self, '_flat')[self._offset + i]
        except (AttributeError, ValueError):
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        # Class methods/properties win over colliding component names. Use
        # string indexing for those components.
        try:
            names = object.__getattribute__(self, '_component_names')
        except AttributeError:
            names = ()
        if name in names and not name.startswith('_') and not hasattr(type(self), name):
            self[name] = value
        else:
            super().__setattr__(name, value)

    def _normalise_key(self, key):
        def index(name):
            try:
                return self.component_names.index(name)
            except ValueError:
                raise KeyError(name) from None

        if isinstance(key, str):
            return index(key)
        if isinstance(key, (list, np.ndarray)):
            arr = np.asarray(key)
            if arr.dtype.kind in 'US' and arr.size:
                return np.asarray([index(name) for name in arr.flat], dtype=np.intp).reshape(
                    arr.shape
                )
        if isinstance(key, tuple):
            return tuple(self._normalise_key(item) for item in key)
        return key

    def _format_component_names(self) -> tuple[str, ...]:
        """Return the names of the vector's output coordinates."""
        return self.component_names

    def __repr__(self) -> str:
        """Return a compact, human-readable vector representation."""
        name = type(self).__name__
        components = self.format(max_tpsa=None, max_terms=3, style='unicode', tol=1e-16)
        components = components.replace('\n', ', ')
        return f'<{name}({components})>'

    # ==================
    # === Attributes ===
    # ==================

    @property
    def component_names(self) -> tuple[str, ...]:
        """Descriptor-ordered names of the full map outputs."""
        return self._component_names

    @property
    def components(self) -> tuple[TpsaSeriesT, ...]:
        """Return immutable references to the mutable stored components."""
        return self.flat

    @property
    def named_components(self) -> Mapping[str, TpsaSeriesT]:
        """Map names to the actual mutable, pointer-stable components."""
        return MappingProxyType(dict(zip(self.component_names, self.components, strict=True)))

    # =======================
    # === TPSA Operations ===
    # =======================

    def _component_index(self, coord: str | int) -> int:
        """Resolve a coordinate name or zero-based integer index."""
        if isinstance(coord, str):
            if coord in self.component_names:
                return self.component_names.index(coord)
        elif isinstance(coord, int) and not isinstance(coord, bool) and 0 <= coord < self.num_vars:
            return coord
        err_mess = f'Not a valid coordinate name or index: {coord}'
        raise ValueError(err_mess)

    def _monomial_rows(
        self, monomials: Sequence[int] | Sequence[Sequence[int]] | np.ndarray
    ) -> np.ndarray:
        """Validate one monomial or a two-dimensional batch of monomials."""
        arr = np.asarray(monomials)
        if arr.ndim not in (1, 2):
            err_mess = 'Monomials must be a vector or a two-dimensional batch'
            raise ValueError(err_mess)
        if arr.shape[-1] != self.descriptor.monomial_length:
            err_mess = f'Monomials must have length {self.descriptor.monomial_length}'
            raise ValueError(err_mess)
        if not np.issubdtype(arr.dtype, np.integer):
            err_mess = 'Monomial exponents must be integers'
            raise ValueError(err_mess)
        rows = arr.reshape(1, -1) if arr.ndim == 1 else arr
        for row in rows:
            mono = tuple(int(v) for v in row)
            if not self.descriptor.is_valid_monomial(mono):
                err_mess = f'Invalid monomial: {mono}'
                raise ValueError(err_mess)
        return arr

    def coefficient(
        self,
        component: str | int,
        monomials: Sequence[int] | Sequence[Sequence[int]] | np.ndarray,
    ) -> float | complex | np.ndarray:
        """Return coefficient(s) from one output series by component name or index."""
        idx = self._component_index(component)
        arr = self._monomial_rows(monomials)
        return self.components[idx].coefficient(arr)

    def set_coefficient(self, component, monomial, value) -> None:
        """Set one coefficient (or batch) of a named output component in place."""
        idx = self._component_index(component)
        arr = self._monomial_rows(monomial)
        self.components[idx].set_coefficients(arr, value)

    def jacobian(self, *, wrt: DerivativeGroup = 'vars') -> TpsaTensor[TpsaSeriesT]:
        """Return the rank-two TPSA-valued Jacobian over selected inputs.

        The argument 'wrt' (with respect to) can be used to specify which
        derivatives to include: 'vars', 'params', or 'all'.
        """
        return self.derivative_tensor(1, wrt=wrt)

    def evaluate_jacobian(
        self,
        var_values: Sequence[Scalar] | np.ndarray | None = None,
        *,
        param_values: Sequence[Scalar] | np.ndarray | None = None,
        wrt: DerivativeGroup = 'vars',
    ) -> np.ndarray:
        """Evaluate the map Jacobian at a numerical phase-space/parameter point.

        By default evaluate at the origin (all variables and parameters zero).
        The result has shape ``(num_outputs, num_inputs)``. This is faster than
        ``jacobian().evaluate()`` because it directly reads the TPSA first-order
        coefficients.

        The argument 'wrt' (with respect to) can be used to specify which
        derivatives to include in num_inputs: 'vars', 'params', or 'all'.
        """
        if wrt == 'params' and self.num_params == 0:
            dtype = complex if self.is_complex else float
            return np.empty((len(self), 0), dtype=dtype)
        if var_values is None and param_values is None:
            if wrt not in ('vars', 'params', 'all'):
                err_mess = 'Unknown differentiation direction'
                raise ValueError(err_mess)
            if wrt == 'vars':
                return np.asarray([tpsa.grad() for tpsa in self.components])
            if wrt == 'params':
                return np.asarray([tpsa.param_grad() for tpsa in self.components])
            return np.asarray(
                [np.concatenate((tpsa.grad(), tpsa.param_grad())) for tpsa in self.components]
            )
        if var_values is None:
            var_values = [0.0] * self.num_vars
        if param_values is None:
            param_values = [0.0] * self.num_params
        return self.jacobian(wrt=wrt).evaluate(var_values=var_values, param_values=param_values)

    def hessian(self, *, wrt: DerivativeGroup = 'vars') -> TpsaTensor[TpsaSeriesT]:
        """Return the rank-three TPSA-valued Hessian over selected inputs.

        Entry ``[i, j, k]`` is the second derivative of output ``i`` with
        respect to inputs ``j`` and ``k`` (variables followed by parameters).
        The argument 'wrt' (with respect to) can be used to specify which
        derivatives to include: 'vars', 'params', or 'all'.
        """
        return self.derivative_tensor(2, wrt=wrt)

    def evaluate_hessian(
        self,
        var_values: Sequence[Scalar] | np.ndarray | None = None,
        *,
        param_values: Sequence[Scalar] | np.ndarray | None = None,
        wrt: DerivativeGroup = 'vars',
    ) -> np.ndarray:
        """Evaluate the map Hessian at a numerical phase-space/parameter point.

        By default evaluate at the origin (all variables and parameters zero).
        The result has shape ``(num_outputs, num_inputs, num_inputs)``. The
        argument 'wrt' (with respect to) can be used to specify which
        derivatives to include in num_inputs: 'vars', 'params', or 'all'.
        """
        if var_values is None:
            var_values = [0.0] * self.num_vars
        if param_values is None:
            param_values = [0.0] * self.num_params
        return self.hessian(wrt=wrt).evaluate(var_values=var_values, param_values=param_values)

    def translate(
        self, offsets: Sequence[Scalar] | np.ndarray
    ) -> TpsaVector[Tpsa] | TpsaVector[ComplexTpsa]:
        """Return the input-translated vector ``V(z + offsets, k)``.

        ``offsets`` has one entry per phase-space variable, in descriptor
        order. Descriptor parameters ``k`` remain unchanged. Real maps are
        promoted to complex when any offset has an imaginary part; the
        original map is never modified.

        For parameter-free descriptors, invoke MAD-NG's native ``translate``.
        Its implementation seeds each substitution with ``setvar``, which
        accepts *only* phase-space variable indices. When descriptor parameters
        are present, use native map composition with their identity TPSAs
        instead; appending zero offsets to the native function is invalid.

        This shifts the map's *arguments*, not its output:
        ``M(z + offsets, k)``, rather than ``M(z, k) + offsets``.
        """
        offsets = tuple(offsets)
        if len(offsets) != self.num_vars:
            err_mess = f'Expected {self.num_vars} offsets, got {len(offsets)}'
            raise ValueError(err_mess)
        if any(not isinstance(value, (SupportsFloat, SupportsComplex)) for value in offsets):
            err_mess = 'Offsets must be real or complex scalars'
            raise TypeError(err_mess)

        complex_needed = self.is_complex or any(complex(value).imag != 0 for value in offsets)

        # Native translate constructs substitutions with mad_*tpsa_setvar.
        # Parameter indices are not legal inputs to setvar, so use the same
        # protected native composition as TpsaTensor.compose for these maps.
        if self.num_params:
            from .map import TpsaMap

            substitutions = [
                self.descriptor.var(
                    index,
                    complex(value) if complex_needed else complex(value).real,
                )
                for index, value in enumerate(offsets, start=1)
            ]
            return cast(
                'TpsaVector[Tpsa] | TpsaVector[ComplexTpsa]',
                self.compose(TpsaMap(substitutions)),
            )

        source = self.to_complex() if complex_needed and not self.is_complex else self
        if complex_needed:
            result = [
                source.descriptor.complex_zero(order=source.descriptor.order)
                for _ in range(source.num_vars)
            ]
            translations = ffi.new('double _Complex[]', [complex(v) for v in offsets])
            protected_func = lib.madng_ctpsa_protected_map_translate_call
            func = lib.mad_ctpsa_translate
        else:
            result = [
                source.descriptor.zero(order=source.descriptor.order)
                for _ in range(source.num_vars)
            ]
            translations = ffi.new('double[]', [complex(v).real for v in offsets])
            protected_func = lib.madng_tpsa_protected_map_translate_call
            func = lib.mad_tpsa_translate
        status = protected_func(
            func,
            source.num_vars,
            source.pointer_array,
            len(offsets),
            translations,
            ffi.new('void*[]', [t.ptr for t in result]),
        )
        if status:
            source.flat[0]._raise_mad_error()
        return cast('TpsaVector[Tpsa] | TpsaVector[ComplexTpsa]', source._new_like(result))

    def norm(self) -> float:
        """Return the native vector norm (sum of component coefficient norms)."""
        if self.is_complex:
            return float(lib.mad_ctpsa_mnrm(self.num_vars, self.pointer_array))
        return float(lib.mad_tpsa_mnrm(self.num_vars, self.pointer_array))

    # ====================
    # === Typing Casts ===
    # ====================

    def to_complex(self) -> TpsaVector[ComplexTpsa]:
        """Promote the components, preserving the TpsaVector container. Only for typing."""
        return cast('TpsaVector[ComplexTpsa]', super().to_complex())

    def substitute(
        self,
        var_subs: SubstitutionGroup | None = None,
        param_subs: SubstitutionGroup | None = None,
        /,
        *,
        full_order: bool = False,
        **substitutions: Scalar | TpsaSeries,
    ) -> TpsaVector[Tpsa] | TpsaVector[ComplexTpsa]:
        """Substitute variables and parameters, preserving the vector type."""
        return cast(
            'TpsaVector[Tpsa] | TpsaVector[ComplexTpsa]',
            super().substitute(var_subs, param_subs, full_order=full_order, **substitutions),
        )

    @overload
    def __getitem__(self, key: int) -> TpsaSeriesT: ...

    @overload
    def __getitem__(self, key: object) -> TpsaSeriesT | TpsaTensor[TpsaSeriesT]: ...

    def __getitem__(self, key: object) -> TpsaSeriesT | TpsaTensor[TpsaSeriesT]:
        """Return a mutable scalar, shared-storage view, or advanced selection.

        See ``TpsaTensor.__getitem__`` for the ownership and copying rules.
        """
        return super().__getitem__(key)


class TpsaVectorField(TpsaVector[TpsaSeriesT]):
    """A vector field on phase space represented by TPSAs.

    A vector field assigns a tangent vector to each point in
    phase space. It describes an infinitesimal generator, rather
    than a finite coordinate transformation.

    Unlike `TpsaMap`, scalar values represent constant vector
    components, and unspecified components are zero.

    The constructor syntax and ownership rules are inherited from `TpsaVector`.
    External inputs are copied by default. All mutations preserve component
    allocations. Pass copy=False for explicit sharing.

    Examples
    --------
    Construct the zero vector field:

    >>> from madng_tpsa import Descriptor, TpsaVectorField
    >>> d = Descriptor(var_names=('x', 'px'), order=4)
    >>> F = TpsaVectorField(d)                # (0, 0)

    Construct a field from TPSA components:

    >>> x, px = d.vars()
    >>> F = TpsaVectorField([px, -x])        # (px, -x)

    Mix TPSAs and constant components:

    >>> F = TpsaVectorField([x, 0.2])       # (x, 0.2)

    Or provide components by name:

    >>> F = TpsaVectorField(d, x=0.1)       # (0.1, 0)

    See Also
    --------
    TpsaVector : General TPSA-valued vectors.
    TpsaMap : Finite coordinate transformations.
    """

    __slots__ = ()

    # ===================================
    # === Construction and Access API ===
    # ===================================

    @classmethod
    def from_generator(
        cls,
        generator: Tpsa | ComplexTpsa,
        *,
        pair_factors: Sequence[float | complex] | None = None,
    ) -> TpsaVectorField[Tpsa] | TpsaVectorField[ComplexTpsa]:
        """Construct the Hamiltonian vector field ``F = -P grad(f)``.

        The default Poisson tensor P is the native canonical matrix S.
        ``pair_factors`` gives one finite, nonzero constant multiplier per
        canonical pair (e.g. -2j for a MAD-NG phasor pair). Non-real factors
        promote the field to complex. External parameters remain spectators.
        ``M.exp_poisson(f, pair_factors=...)`` uses this same convention.
        """
        if not isinstance(generator, (Tpsa, ComplexTpsa)):
            err_mess = 'Generator must be a Tpsa or ComplexTpsa'
            raise TypeError(err_mess)
        descriptor = generator.descriptor
        if descriptor.num_vars % 2:
            err_mess = 'Hamiltonian fields require an even number of variables'
            raise ValueError(err_mess)
        factors = (
            normalise_pair_factors(pair_factors, descriptor.num_vars // 2)
            if pair_factors is not None
            else None
        )
        if isinstance(generator, ComplexTpsa):
            output = [
                descriptor.complex_zero(order=descriptor.order) for _ in range(descriptor.num_vars)
            ]
            protected_func = lib.madng_ctpsa_protected_scalar_to_map_call
            func = lib.mad_ctpsa_vec2fld
        else:
            output = [descriptor.zero(order=descriptor.order) for _ in range(descriptor.num_vars)]
            protected_func = lib.madng_tpsa_protected_scalar_to_map_call
            func = lib.mad_tpsa_vec2fld
        status = protected_func(
            func,
            descriptor.num_vars,
            generator.ptr,
            ffi.new('void*[]', [t.ptr for t in output]),
        )
        if status:
            generator._raise_mad_error()
        if factors is not None and any(factor != 1 for factor in factors):
            return cast(
                'TpsaVectorField[Tpsa] | TpsaVectorField[ComplexTpsa]',
                TpsaVectorField(
                    [component * factors[i // 2] for i, component in enumerate(output)]
                ),
            )
        return cast(
            'TpsaVectorField[Tpsa] | TpsaVectorField[ComplexTpsa]',
            TpsaVectorField(output, copy=False),
        )

    def to_generator(
        self,
        *,
        extend_order: bool = False,
        validate: bool = True,
        atol: float = 1e-12,
        rtol: float = 1e-10,
        pair_factors: Sequence[float | complex] | None = None,
    ) -> Tpsa | ComplexTpsa:
        """Recover a scalar generator from a Hamiltonian vector field.

        Use MAD-NG's native ``fld2vec`` to invert ``from_generator``:
        the field is interpreted as ``F = -P grad(f)``, with canonical
        variable ordering ``(q1, p1, q2, p2, ...)``. ``pair_factors`` specifies
        the same constant pair multipliers of P as in ``from_generator``.
        Each pair is divided by its factor before native integration.
        The recovered generator has its phase-space-independent integration
        term ``C(parameters)``
        fixed to zero. With extend_order=True, use a descriptor of one
        higher total order, increasing the individual variable caps by one
        and preserving the parameter caps. This makes the top-order
        Hamiltonian of a Taylor map representable.

        With ``validate=True`` (default), reconstruct the field from the
        candidate generator and compare *all* represented coefficients.
        Raise ``ValueError`` if the field is non-Hamiltonian, or if a
        generator needs an order not representable by this descriptor.
        Use ``validate=False`` only for deliberate projections/truncations.
        """
        if self.num_vars % 2:
            err_mess = 'Hamiltonian fields require an even number of variables'
            raise ValueError(err_mess)
        if not np.isfinite(atol) or not np.isfinite(rtol) or atol < 0 or rtol < 0:
            err_mess = 'Validation tolerances must be finite and non-negative'
            raise ValueError(err_mess)
        factors = (
            normalise_pair_factors(pair_factors, self.num_vars // 2)
            if pair_factors is not None
            else None
        )
        if extend_order:
            d = self.descriptor
            gd = Descriptor(
                var_names=d.var_names,
                order=d.order + 1,
                param_names=d.param_names,
                param_order=d.param_order,
                max_orders=tuple(cap + 1 for cap in d.max_orders[: d.num_vars])
                + d.max_orders[d.num_vars :],
            )
            if self.norm() == 0.0:
                complex_needed = self.is_complex or (
                    factors is not None and any(isinstance(f, complex) for f in factors)
                )
                return gd.complex_zero() if complex_needed else gd.zero()
            lifted = self.change_descriptor(gd, truncation_order=gd.order)
            return lifted.to_generator(
                validate=validate, atol=atol, rtol=rtol, pair_factors=factors
            )
        source: TpsaVectorField = self
        if factors is not None and any(factor != 1 for factor in factors):
            source = TpsaVectorField(
                [
                    cast('Tpsa | ComplexTpsa', component) / factors[i // 2]
                    for i, component in enumerate(self.flat)
                ]
            )
        if source.is_complex:
            result = self.descriptor.complex_zero(order=self.descriptor.order)
            protected_func = lib.madng_ctpsa_protected_map_to_scalar_call
            func = lib.mad_ctpsa_fld2vec
        else:
            result = self.descriptor.zero(order=self.descriptor.order)
            protected_func = lib.madng_tpsa_protected_map_to_scalar_call
            func = lib.mad_tpsa_fld2vec
        status = protected_func(
            func,
            self.num_vars,
            source.pointer_array,
            result.ptr,
        )
        if status:
            source.flat[0]._raise_mad_error()

        if self.num_params:
            # Work around upstream fld2vec's 0/0 in parameter-only slots.
            # Bulk read/write avoids rebuilding every finite monomial and
            # does not hide non-finite coefficients in dynamical terms.
            values = result._coefficient_array()
            bad = np.flatnonzero(~np.isfinite(values))
            if bad.size:
                po = ffi.new('unsigned char*')
                for i in bad:
                    total = lib.mad_desc_mono(self.descriptor.ptr, int(i), 0, ffi.NULL, po)
                    if total != po[0] or np.isinf(values[i]):
                        err_mess = 'Non-finite dynamical coefficient from fld2vec'
                        raise ValueError(err_mess)
                values[bad] = 0
                result = result._with_coefficients(values)

        if validate:
            rebuilt = TpsaVectorField.from_generator(result, pair_factors=factors)
            for name, original, reconstructed in zip(
                self.component_names, self.flat, rebuilt.flat, strict=True
            ):
                if not original.is_close(reconstructed, atol=atol, rtol=rtol):
                    err_mess = (
                        'Field is not representable as a Hamiltonian generator '
                        f'at the descriptor truncation order: coordinate {name}. '
                        'The field may be non-integrable or require higher order.'
                    )
                    raise ValueError(err_mess)
        return result

    # =======================
    # === TPSA Operations ===
    # =======================

    def act_on(self, other: Tpsa | ComplexTpsa) -> Tpsa | ComplexTpsa:
        """Apply the directional derivative on ``other``: F^i ∂_i f."""
        if not isinstance(other, (Tpsa, ComplexTpsa)):
            err_mess = 'Can only apply directional derivative on scalar field!'
            raise ValueError(err_mess)
        left, right, complex_needed = _align_descriptors(
            self, other, extend_left=True, extend_right=False
        )
        if complex_needed:
            result = left.descriptor.complex_zero(order=left.descriptor.order)
            protected_func = lib.madng_ctpsa_protected_map_scalar_pair_call
            func = lib.mad_ctpsa_fgrad
        else:
            result = left.descriptor.zero(order=left.descriptor.order)
            protected_func = lib.madng_tpsa_protected_map_scalar_pair_call
            func = lib.mad_tpsa_fgrad
        status = protected_func(
            func,
            left.num_vars,
            left.pointer_array,
            right.ptr,
            result.ptr,
        )
        if status:
            left.flat[0]._raise_mad_error()
        return result

    def lie_bracket(
        self, other: TpsaVectorField[MapSeriesT]
    ) -> TpsaVectorField[Tpsa] | TpsaVectorField[ComplexTpsa]:
        """Return the Lie bracket of two vector fields: [F, G]^i = F^j ∂_j G^i - G^j ∂_j F^i."""
        if not isinstance(other, TpsaVectorField):
            err_mess = f'Can only take Lie bracket with another TpsaVectorField! Got {type(other)}'
            raise TypeError(err_mess)
        left, right, complex_needed = _align_descriptors(
            self, other, extend_left=True, extend_right=True
        )
        if complex_needed:
            result = [
                left.descriptor.complex_zero(order=left.descriptor.order)
                for _ in range(left.num_vars)
            ]
            protected_func = lib.madng_ctpsa_protected_map_pair_call
            func = lib.mad_ctpsa_liebra
        else:
            result = [
                left.descriptor.zero(order=left.descriptor.order) for _ in range(left.num_vars)
            ]
            protected_func = lib.madng_tpsa_protected_map_pair_call
            func = lib.mad_tpsa_liebra
        status = protected_func(
            func,
            left.num_vars,
            left.pointer_array,
            right.pointer_array,
            ffi.new('void*[]', [t.ptr for t in result]),
        )
        if status:
            self.flat[0]._raise_mad_error()
        return cast('TpsaVectorField[Tpsa] | TpsaVectorField[ComplexTpsa]', self._new_like(result))

    # TODO: G.lie_transform(F) = exp(lie_bracket(F, .)) G

    def compose(
        self, other: TpsaMap[MapSeriesT], *, full_order: bool = False
    ) -> TpsaVector[Tpsa] | TpsaVector[ComplexTpsa]:
        """Component substitution of a vector field with a map."""
        # NEED to return a TpsaVector as this is substitution, not composition
        return TpsaVector(super().compose(other, full_order=full_order).flat, copy=False)

    # ====================
    # === Typing Casts ===
    # ====================

    def to_complex(self) -> TpsaVectorField[ComplexTpsa]:
        """Promote the components, preserving the TpsaVectorField container. Only for typing."""
        return cast('TpsaVectorField[ComplexTpsa]', super().to_complex())

    def substitute(
        self,
        var_subs: SubstitutionGroup | None = None,
        param_subs: SubstitutionGroup | None = None,
        /,
        *,
        full_order: bool = False,
        **substitutions: Scalar | TpsaSeries,
    ) -> TpsaVectorField[Tpsa] | TpsaVectorField[ComplexTpsa]:
        """Substitute variables and parameters, preserving the vector field type."""
        return cast(
            'TpsaVectorField[Tpsa] | TpsaVectorField[ComplexTpsa]',
            super().substitute(var_subs, param_subs, full_order=full_order, **substitutions),
        )
