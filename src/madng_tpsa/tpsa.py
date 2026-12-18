"""Real truncated power series objects.

``Tpsa`` stores real coefficients in a :class:`~madng_tpsa.Descriptor`-defined
algebraic space. It provides arithmetic, calculus, and elementary functions on
truncated multivariate power series.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, SupportsComplex, SupportsFloat, overload

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from typing import Any, Literal

    from ._typing import DerivativeDirection, DerivativeSpec
    from .complex_tpsa import ComplexTpsa
    from .descriptor import Descriptor
    from .map import TpsaMap

import operator
from numbers import Integral

import numpy as np

from . import _cffi
from ._cffi import ffi, lib
from ._poisson import normalise_pair_factors
from ._scalar import as_real_scalar, is_complex_scalar
from ._tpsa_base import _TpsaBase
from .descriptor import _NativeDescriptor
from .errors import TpsaError


class Tpsa(_TpsaBase[float, SupportsFloat]):
    """A truncated power series in the algebraic space defined by a descriptor.

    Scalar TPSAs are mutable and own their native coefficient allocation.
    Assignment to another Python name or insertion into a tensor does not
    copy that allocation. ``const_part``, ``set()``, ``update()`` and
    ``clear()`` modify the scalar itself and are visible through all aliases.
    Use ``copy()``, ``copy.copy()`` or ``copy.deepcopy()`` for an independent
    scalar with the same descriptor.
    """

    __slots__ = ('_descriptor', '_ptr', '__weakref__')

    _UFUNC_DISPATCH = _TpsaBase._UFUNC_DISPATCH | {
        np.absolute: operator.abs,
        np.atan2: lambda left, right: (
            left.atan2(right)
            if isinstance(left, Tpsa)
            else right.descriptor.constant(float(left)).atan2(right)
        ),
        np.hypot: lambda left, right: (
            left.hypot(right) if isinstance(left, Tpsa) else right.hypot(left)
        ),
    }

    def __init__(self, descriptor: Descriptor, truncation_order: int | None = None) -> None:
        """Create a zero series on ``descriptor``."""
        if truncation_order is None:
            truncation_order = lib.mad_tpsa_dflt
        else:
            truncation_order = self._validate_degree(truncation_order, descriptor.order)
        self._descriptor = descriptor
        self._ptr = lib.mad_tpsa_newd(descriptor.ptr, truncation_order)
        descriptor._tpsas[int(ffi.cast('uintptr_t', self._ptr))] = self

    @classmethod
    def from_ptr(
        cls, ptr: Any, descriptor: Descriptor | None = None, *, become_owner: bool = False
    ) -> Tpsa:
        """Retrieve an existing TPSA or adopt an unwrapped native allocation.

        An existing wrapper is returned regardless of the number of labelled
        descriptors sharing its native descriptor.

        For an unknown pointer, become_owner=True transfers ownership on success.
        An explicit labelled descriptor is required in that case.

        Parameters
        ----------
        ptr:
            Raw CFFI TPSA pointer.
        descriptor:
            Labelled descriptor of this TPSA. Required for adoption of an
            unknown pointer; optional when retrieving an existing wrapper.
        become_owner:
            Set it to ``True`` only when ``ptr`` points to a freshly allocated
            C object that has no Python wrapper yet, i.e. the call site created
            the allocation and is handing ownership. The default ``False``
            treats an unknown pointer as a bug and will raise.
        """
        if ptr == ffi.NULL:
            err_mess = 'Cannot wrap a null TPSA pointer'
            raise ValueError(err_mess)
        key = int(ffi.cast('uintptr_t', ptr))
        native_desc_ptr = lib.mad_tpsa_desc(ptr)
        native_desc = _NativeDescriptor.lookup(native_desc_ptr)
        existing = None if native_desc is None else native_desc.tpsas.get(key)

        if existing is not None:
            if descriptor is not None and existing.descriptor is not descriptor:
                err_mess = 'TPSA is already wrapped with a different labelled descriptor'
                raise ValueError(err_mess)
            return existing

        if not become_owner:
            err_mess = (
                'No live TPSA wrapper exists for this pointer. '
                'Use become_owner=True to adopt a newly allocated TPSA.'
            )
            raise ValueError(err_mess)

        # From here onwards, the native allocation has no Python owner.
        if descriptor is None:
            err_mess = 'An explicit descriptor is required to adopt a newly allocated TPSA'
            raise ValueError(err_mess)
        if descriptor.ptr != native_desc_ptr:
            err_mess = 'Supplied descriptor does not match the native TPSA'
            raise ValueError(err_mess)

        result = cls.__new__(cls)
        result._descriptor = descriptor
        result._ptr = ptr
        descriptor._owner.tpsas[key] = result
        return result

    def __del__(self) -> None:
        # The underlying object, or the library might have already been released,
        # if not release the handle now.
        ptr = getattr(self, '_ptr', None)
        if ptr is not None:
            self._ptr = None
            native_lib = getattr(_cffi, 'lib', None)
            if native_lib is not None:
                native_lib.mad_tpsa_del(ptr)

    @property
    def ptr(self) -> Any:
        """Borrow the native TPSA pointer; keep this scalar alive while using it.

        Do not free it or adopt it into another owning wrapper. Native writes
        mutate this scalar and all aliases, including tensor components.
        """
        return self._ptr

    @property
    def descriptor(self) -> Descriptor:
        """Descriptor that defines this series' variables, parameters, and order."""
        return self._descriptor

    @property
    def truncation_order(self) -> int:
        """Maximum order stored by this series."""
        highest_non_zero_order = False
        return lib.mad_tpsa_ord(self._ptr, highest_non_zero_order)

    @property
    def degree(self) -> int:
        """Highest order currently containing a non-zero coefficient."""
        highest_non_zero_order = True
        return lib.mad_tpsa_ord(self._ptr, highest_non_zero_order)

    @property
    def const_part(self) -> float:
        """Constant coefficient of the series."""
        return lib.mad_tpsa_geti(self._ptr, 0)

    @const_part.setter
    def const_part(self, value: SupportsFloat) -> None:
        """Mutate this scalar's constant coefficient, including all its aliases."""
        lib.mad_tpsa_seti(self._ptr, 0, 0.0, as_real_scalar(value))

    def get(self, monomial: Iterable[int]) -> float:
        """Return the coefficient for ``monomial``."""
        monomial_orders = list(monomial)
        self._check_monomial(monomial_orders)
        monomial_arr = ffi.new('unsigned char[]', monomial_orders)
        return lib.mad_tpsa_getm(self._ptr, len(monomial_orders), monomial_arr)

    def set(self, monomial: Iterable[int], value: SupportsFloat) -> None:
        """Set the coefficient for ``monomial``."""
        monomial_orders = list(monomial)
        self._check_monomial(monomial_orders)
        monomial_arr = ffi.new('unsigned char[]', monomial_orders)
        lib.mad_tpsa_setm(self._ptr, len(monomial_orders), monomial_arr, 0.0, as_real_scalar(value))

    def monomial_coeffs(self, tol: SupportsFloat = 1e-14) -> dict[tuple[int, ...], float]:
        """Return stored coefficients larger than ``tol`` in absolute value.

        Keys are full monomial tuples with one entry per variable and parameter.
        """
        monomial_len = self.descriptor.monomial_length
        monomial_arr = ffi.new('unsigned char[]', monomial_len)
        coeff_ptr = ffi.new('double*')
        coeffs: dict[tuple[int, ...], float] = {}

        i = -1
        while (i := lib.mad_tpsa_cycle(self._ptr, i, monomial_len, monomial_arr, coeff_ptr)) >= 0:
            coefficient = coeff_ptr[0]
            if abs(coefficient) <= tol:
                continue
            monomial = tuple(monomial_arr)
            coeffs[monomial] = coefficient

        return coeffs

    def homogeneous(self, degree: int, *, wrt: str | tuple[str, ...] = 'all') -> Tpsa:
        """Select combined ('all'), phase-space ('vars'), or parameter degree.

        A tuple of argument names selects their summed degree.

        Grouped selection retains the original total allocation order because
        the selected terms can have a higher combined degree.
        """
        if wrt != 'all':
            return self._homogeneous_grouped(degree, wrt)
        degree = self._validate_degree(degree, self.truncation_order)
        result = self.descriptor.zero(order=degree)
        lib.mad_tpsa_getord(self._ptr, result._ptr, degree)
        return result

    def truncate(self, degree: int) -> Tpsa:
        """Return the TPSA truncated through `degree`."""
        degree = self._validate_degree(degree, self.truncation_order)
        result = self.descriptor.zero(order=degree)
        lib.mad_tpsa_cutord(self._ptr, result._ptr, degree + 1)
        return result

    def clear_order(self, degree: int) -> Tpsa:
        """Return a copy with homogeneous order `degree` removed."""
        degree = self._validate_degree(degree, self.truncation_order)
        result = self.copy()
        lib.mad_tpsa_clrord(result._ptr, degree)
        return result

    def is_zero(self) -> bool:
        """Return whether this series has no non-zero coefficients."""
        return bool(lib.mad_tpsa_isnul(self._ptr))

    def is_constant(self) -> bool:
        """Return whether this series has no non-constant coefficients."""
        return bool(lib.mad_tpsa_isval(self._ptr))

    def clear(self) -> None:
        """Set all coefficients to zero in place."""
        lib.mad_tpsa_clear(self._ptr)

    def grad(self) -> list[float]:
        """First-order coefficients for the descriptor variables."""
        return self.linear_coefficients.tolist()

    def param_grad(self) -> list[float]:
        """First-order coefficients for the descriptor parameters."""
        return self.linear_param_coefficients.tolist()

    def copy(self) -> Tpsa:
        """Return an independent copy of this series."""
        result = self.descriptor.zero(order=self.truncation_order)
        lib.mad_tpsa_copy(self._ptr, result._ptr)
        return result

    def integrate(self, wrt: DerivativeDirection) -> Tpsa:
        """Return the formal integral with respect to ``wrt``.

        Parameters
        ----------
        wrt
            May be a label, a 1-based variable/parameter index, or a TPSA identity
            variable with exactly one first-order monomial of coefficient 1. See
            :meth:`_resolve_single_monomial` for accepted inputs.
        """
        variable_index = self._integration_index(wrt)
        result = self.descriptor.zero(order=self.truncation_order)
        lib.mad_tpsa_integ(self._ptr, result._ptr, variable_index)
        return result

    def derivative(self, *wrt: DerivativeSpec, orders: Sequence[int] | None = None) -> Tpsa:
        """Differentiate along one or more directions, optionally with multiplicities.

        Examples: ``f.derivative(('k', 2), 'q')`` or
        ``f.derivative(orders=(1, 0, 2))``. Direction indices are 1-based.
        """
        from ._derivatives import resolve_derivative_orders

        return self._derivative_from_orders(
            resolve_derivative_orders(self.descriptor, *wrt, orders=orders)
        )

    def _derivative_from_orders(self, orders: tuple[int, ...]) -> Tpsa:
        """Differentiate using an already validated exponent vector."""
        if sum(orders) > self.truncation_order or not self.descriptor.is_valid_monomial(orders):
            return self.descriptor.zero(order=self.truncation_order)
        if any(orders[self.descriptor.num_vars :]):
            # Native multi-index derivatives omit parameter multiplicities.
            current: Tpsa = self
            for index, multiplicity in enumerate(orders, start=1):
                for _ in range(multiplicity):
                    result = self.descriptor.zero(order=self.truncation_order)
                    lib.mad_tpsa_deriv(current._ptr, result._ptr, index)
                    current = result
            return current

        result = self.descriptor.zero(order=self.truncation_order)
        monomial_arr = ffi.new('unsigned char[]', orders)
        lib.mad_tpsa_derivm(self._ptr, result._ptr, len(orders), monomial_arr)
        return result

    @overload
    def poisson_bracket(
        self,
        other: Tpsa,
        num_pairs: Literal['all'] | int = 'all',
        *,
        pair_factors: Sequence[float] | None = None,
    ) -> Tpsa: ...

    @overload
    def poisson_bracket(
        self,
        other: Tpsa,
        num_pairs: Literal['all'] | int = 'all',
        *,
        pair_factors: Sequence[float | complex],
    ) -> Tpsa | ComplexTpsa: ...

    def poisson_bracket(
        self,
        other: Tpsa,
        num_pairs: Literal['all'] | int = 'all',
        *,
        pair_factors: Sequence[float | complex] | None = None,
    ) -> Tpsa | ComplexTpsa:
        """Return the Poisson bracket over the selected variable pairs.

        ``pair_factors`` gives one constant, nonzero multiplier per selected
        pair, in descriptor order. By default all factors are one. Non-real
        factors promote the result to ComplexTpsa. Parameters are not paired.
        """
        self._check_compatible(other)

        if num_pairs == 'all':
            c_num_vars = 0
        else:
            if not isinstance(num_pairs, int) or isinstance(num_pairs, bool):
                message = "Parameter num_pairs must be 'all' or an integer"
                raise ValueError(message)
            c_num_vars = 2 * int(num_pairs)
            if not 0 < c_num_vars <= self.descriptor.num_vars:
                raise ValueError(
                    f'Parameter num_pairs must satisfy '
                    f'0 < 2 * num_pairs <= {self.descriptor.num_vars}',
                )

        factors = None
        if pair_factors is not None:
            n = (c_num_vars or self.descriptor.num_vars) // 2
            factors = normalise_pair_factors(pair_factors, n)
            c_num_vars = 2 * n
            if any(isinstance(factor, complex) for factor in factors):
                from .complex_tpsa import ComplexTpsa

                return ComplexTpsa.from_tpsa(self).poisson_bracket(
                    ComplexTpsa.from_tpsa(other), num_pairs, pair_factors=factors
                )
            if not factors:
                return self.descriptor.zero()
            if any(factor != factors[0] for factor in factors[1:]):
                # Avoid subtraction of large prefix brackets for mixed tensors.
                result = self.descriptor.zero()
                for i, factor in enumerate(factors):
                    q, p = 2 * i + 1, 2 * i + 2
                    result += factor.real * (
                        self.derivative(q) * other.derivative(p)
                        - self.derivative(p) * other.derivative(q)
                    )
                return result

        result = self.descriptor.zero()
        lib.mad_tpsa_poisbra(self._ptr, other._ptr, result._ptr, c_num_vars)
        if factors is not None and factors[0] != 1:
            return result * factors[0].real
        return result

    # --- arithmetic (fresh result on the same descriptor; scalars mix freely) --- #

    def _binary_op(self, other: Tpsa, fn: str) -> Tpsa:
        self._check_compatible(other)
        result = self.descriptor.zero()
        function = ffi.addressof(lib, fn)
        status = lib.madng_tpsa_protected_binary_call(
            function,
            self._ptr,
            other._ptr,
            result._ptr,
        )
        if status:
            self._raise_mad_error()
        return result

    def _coerce_operand(self, other: Tpsa | SupportsFloat) -> Tpsa:
        if isinstance(other, Tpsa):
            self._check_compatible(other)
            return other
        return self.descriptor.constant(as_real_scalar(other))

    def to_complex(self) -> ComplexTpsa:
        """Return an independent complex TPSA with the same active order."""
        from .complex_tpsa import ComplexTpsa

        return ComplexTpsa.from_tpsa(self)

    def _unary_op(self, fn: str) -> Tpsa:
        result = self.descriptor.zero()
        function = ffi.addressof(lib, fn)
        status = lib.madng_tpsa_protected_unary_call(function, self._ptr, result._ptr)
        if status:
            self._raise_mad_error()
        return result

    def _two_output_unary_op(self, fn: str) -> tuple[Tpsa, Tpsa]:
        first = self.descriptor.zero()
        second = self.descriptor.zero()
        function = ffi.addressof(lib, fn)
        status = lib.madng_tpsa_protected_two_output_call(
            function,
            self._ptr,
            first._ptr,
            second._ptr,
        )
        if status:
            self._raise_mad_error()
        return first, second

    def equals(self, other: Tpsa, tol: SupportsFloat = 0.0) -> bool:
        """Return whether this series and ``other`` have matching coefficients."""
        if not self._compatible(other):
            return False
        return bool(lib.mad_tpsa_equ(self._ptr, other._ptr, float(tol)))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Tpsa):
            return False
        return self.equals(other)

    @overload
    def __add__(self, other: Tpsa | SupportsFloat) -> Tpsa: ...

    @overload
    def __add__(self, other: SupportsComplex) -> ComplexTpsa: ...

    def __add__(self, other: Tpsa | SupportsFloat | SupportsComplex) -> Tpsa | ComplexTpsa:
        if isinstance(other, Tpsa):
            return self._binary_op(other, 'mad_tpsa_add')

        if isinstance(other, SupportsFloat) and not is_complex_scalar(other):
            result = self.descriptor.zero()
            lib.mad_tpsa_axpb(1.0, self._ptr, float(other), result._ptr)
            return result

        if isinstance(other, SupportsComplex):
            return self.to_complex() + complex(other)

        return NotImplemented

    __radd__ = __add__

    @overload
    def __sub__(self, other: Tpsa | SupportsFloat) -> Tpsa: ...

    @overload
    def __sub__(self, other: SupportsComplex) -> ComplexTpsa: ...

    def __sub__(self, other: Tpsa | SupportsFloat | SupportsComplex) -> Tpsa | ComplexTpsa:
        if isinstance(other, Tpsa):
            return self._binary_op(other, 'mad_tpsa_sub')

        if isinstance(other, SupportsFloat) and not is_complex_scalar(other):
            return self.__add__(-float(other))

        if isinstance(other, SupportsComplex):
            return self.to_complex() - complex(other)

        return NotImplemented

    @overload
    def __rsub__(self, other: SupportsFloat) -> Tpsa: ...

    @overload
    def __rsub__(self, other: SupportsComplex) -> ComplexTpsa: ...

    def __rsub__(self, other: SupportsFloat | SupportsComplex) -> Tpsa | ComplexTpsa:
        if isinstance(other, SupportsFloat) and not is_complex_scalar(other):
            result = self.descriptor.zero()
            lib.mad_tpsa_axpb(-1.0, self._ptr, float(other), result._ptr)
            return result

        if isinstance(other, SupportsComplex):
            return complex(other) - self.to_complex()

        return NotImplemented

    @overload
    def __mul__(self, other: Tpsa | SupportsFloat) -> Tpsa: ...

    @overload
    def __mul__(self, other: SupportsComplex) -> ComplexTpsa: ...

    def __mul__(self, other: Tpsa | SupportsFloat | SupportsComplex) -> Tpsa | ComplexTpsa:
        if isinstance(other, Tpsa):
            return self._binary_op(other, 'mad_tpsa_mul')

        if isinstance(other, SupportsFloat) and not is_complex_scalar(other):
            result = self.descriptor.zero()
            lib.mad_tpsa_scl(self._ptr, float(other), result._ptr)
            return result

        if isinstance(other, SupportsComplex):
            return self.to_complex() * complex(other)

        return NotImplemented

    __rmul__ = __mul__

    @overload
    def __truediv__(self, other: Tpsa | SupportsFloat) -> Tpsa: ...

    @overload
    def __truediv__(self, other: SupportsComplex) -> ComplexTpsa: ...

    def __truediv__(self, other: Tpsa | SupportsFloat | SupportsComplex) -> Tpsa | ComplexTpsa:
        if isinstance(other, Tpsa):
            return self._binary_op(other, 'mad_tpsa_div')

        if isinstance(other, SupportsFloat) and not is_complex_scalar(other):
            if other == 0:
                message = 'Division by zero scalar'
                raise ZeroDivisionError(message)
            result = self.descriptor.zero()
            lib.mad_tpsa_divn(self._ptr, float(other), result._ptr)
            return result

        if isinstance(other, SupportsComplex):
            return self.to_complex() / complex(other)

        return NotImplemented

    @overload
    def __rtruediv__(self, other: SupportsFloat) -> Tpsa: ...

    @overload
    def __rtruediv__(self, other: SupportsComplex) -> ComplexTpsa: ...

    def __rtruediv__(self, other: SupportsFloat | SupportsComplex) -> Tpsa | ComplexTpsa:
        if isinstance(other, SupportsFloat) and not is_complex_scalar(other):
            if self.const_part == 0:
                message = 'Cannot divide by a TPSA with zero constant coefficient'
                raise ZeroDivisionError(message)
            result = self.descriptor.zero()
            lib.mad_tpsa_inv(self._ptr, float(other), result._ptr)
            return result

        if isinstance(other, SupportsComplex):
            return complex(other) / self.to_complex()

        return NotImplemented

    @overload
    def __pow__(self, other: TpsaMap) -> Tpsa | ComplexTpsa: ...

    @overload
    def __pow__(self, other: Tpsa | SupportsFloat) -> Tpsa: ...

    @overload
    def __pow__(self, other: SupportsComplex) -> ComplexTpsa: ...

    def __pow__(
        self, other: Tpsa | SupportsFloat | SupportsComplex | TpsaMap
    ) -> Tpsa | ComplexTpsa:
        from .composition import compose
        from .map import TpsaMap

        if isinstance(other, TpsaMap):
            return compose(self, other)
        if isinstance(other, Tpsa):
            return self._binary_op(other, 'mad_tpsa_pow')

        if isinstance(other, Integral):
            exponent = int(other)
            if exponent < 0 and self.const_part == 0:
                message = 'Negative power requires a nonzero constant coefficient'
                raise ZeroDivisionError(message)
            result = self.descriptor.zero()
            lib.mad_tpsa_powi(self._ptr, exponent, result._ptr)
            return result

        if isinstance(other, SupportsFloat) and not is_complex_scalar(other):
            exponent = float(other)
            if exponent.is_integer() and -(2**31) <= exponent < 2**31:
                return self ** int(exponent)
            if self.const_part <= 0:
                message = 'Noninteger real powers require a positive constant coefficient'
                raise ValueError(message)
            result = self.descriptor.zero()
            lib.mad_tpsa_pown(self._ptr, exponent, result._ptr)
            return result

        if isinstance(other, SupportsComplex):
            return self.to_complex() ** complex(other)

        return NotImplemented

    @overload
    def __rpow__(self, other: SupportsFloat) -> Tpsa: ...

    @overload
    def __rpow__(self, other: SupportsComplex) -> ComplexTpsa: ...

    def __rpow__(self, other: SupportsFloat | SupportsComplex) -> Tpsa | ComplexTpsa:
        if isinstance(other, SupportsFloat) and not is_complex_scalar(other):
            base = float(other)
            if base <= 0:
                message = 'A real scalar base must be positive for a TPSA exponent'
                raise ValueError(message)
            return (self * float(np.log(base))).exp()

        if isinstance(other, SupportsComplex):
            return complex(other) ** self.to_complex()

        return NotImplemented

    def __neg__(self) -> Tpsa:
        return self * -1.0

    def __pos__(self) -> Tpsa:
        return self.copy()

    def __abs__(self) -> Tpsa:
        return self.abs()

    def __lt__(self, other: SupportsFloat) -> bool:
        return self.const_part < as_real_scalar(other)

    def __le__(self, other: SupportsFloat) -> bool:
        return self.const_part <= as_real_scalar(other)

    def __gt__(self, other: SupportsFloat) -> bool:
        return self.const_part > as_real_scalar(other)

    def __ge__(self, other: SupportsFloat) -> bool:
        return self.const_part >= as_real_scalar(other)

    def abs(self) -> Tpsa:
        """Return the TPSA absolute value determined by the constant coefficient."""
        return self._unary_op('mad_tpsa_abs')

    def norm(self) -> float:
        """Return the sum of absolute values of the stored coefficients."""
        return lib.mad_tpsa_nrm(self._ptr)

    def unit(self) -> Tpsa:
        """Return this series divided by the magnitude of its constant coefficient."""
        if self.const_part == 0.0:
            message = 'Cannot normalise a TPSA with zero constant part'
            raise ZeroDivisionError(message)
        return self._unary_op('mad_tpsa_unit')

    def sqrt(self) -> Tpsa:
        """Return the square root of this series."""
        return self._unary_op('mad_tpsa_sqrt')

    def exp(self) -> Tpsa:
        """Return the exponential of this series."""
        return self._unary_op('mad_tpsa_exp')

    def log(self) -> Tpsa:
        """Return the natural logarithm of this series."""
        return self._unary_op('mad_tpsa_log')

    def sin(self) -> Tpsa:
        """Return the sine of this series."""
        return self._unary_op('mad_tpsa_sin')

    def cos(self) -> Tpsa:
        """Return the cosine of this series."""
        return self._unary_op('mad_tpsa_cos')

    def tan(self) -> Tpsa:
        """Return the tangent of this series."""
        return self._unary_op('mad_tpsa_tan')

    def sinc(self) -> Tpsa:
        r"""Return :math:`\sin(x) / x` for this series (the unnormalised sinc)."""
        return self._unary_op('mad_tpsa_sinc')

    def asin(self) -> Tpsa:
        """Return the inverse sine of this series."""
        return self._unary_op('mad_tpsa_asin')

    def acos(self) -> Tpsa:
        """Return the inverse cosine of this series."""
        return self._unary_op('mad_tpsa_acos')

    def atan(self) -> Tpsa:
        """Return the inverse tangent of this series."""
        return self._unary_op('mad_tpsa_atan')

    def sincos(self) -> tuple[Tpsa, Tpsa]:
        r"""Return :math:`(\sin(x), \cos(x))` for this series."""
        return self._two_output_unary_op('mad_tpsa_sincos')

    def sincosq(self) -> tuple[Tpsa, Tpsa]:
        r"""Return :math:`(\operatorname{sinc}(\sqrt{x}), \cos(\sqrt{x}))` for this series."""
        return self._two_output_unary_op('mad_tpsa_sincosq')

    def sincosmq(self) -> tuple[Tpsa, Tpsa]:
        r"""Return two related trigonometric series.

        :math:`((\operatorname{sinc}(\sqrt{x}) - 1) / x,
        (\cos(\sqrt{x}) - 1) / x)`.
        """
        return self._two_output_unary_op('mad_tpsa_sincosmq')

    def sinh(self) -> Tpsa:
        """Return the hyperbolic sine of this series."""
        return self._unary_op('mad_tpsa_sinh')

    def cosh(self) -> Tpsa:
        """Return the hyperbolic cosine of this series."""
        return self._unary_op('mad_tpsa_cosh')

    def tanh(self) -> Tpsa:
        """Return the hyperbolic tangent of this series."""
        return self._unary_op('mad_tpsa_tanh')

    def sinhc(self) -> Tpsa:
        r"""Return :math:`\sinh(x) / x` for this series (the unnormalised sinhc)."""
        return self._unary_op('mad_tpsa_sinhc')

    def asinh(self) -> Tpsa:
        """Return the inverse hyperbolic sine of this series."""
        return self._unary_op('mad_tpsa_asinh')

    def acosh(self) -> Tpsa:
        """Return the inverse hyperbolic cosine of this series."""
        return self._unary_op('mad_tpsa_acosh')

    def atanh(self) -> Tpsa:
        """Return the inverse hyperbolic tangent of this series."""
        return self._unary_op('mad_tpsa_atanh')

    def sincosh(self) -> tuple[Tpsa, Tpsa]:
        r"""Return :math:`(\sinh(x), \cosh(x))` for this series."""
        return self._two_output_unary_op('mad_tpsa_sincosh')

    def sincoshq(self) -> tuple[Tpsa, Tpsa]:
        r"""Return :math:`(\operatorname{sinhc}(\sqrt{x}), \cosh(\sqrt{x}))` for this series."""
        return self._two_output_unary_op('mad_tpsa_sincoshq')

    def sincoshmq(self) -> tuple[Tpsa, Tpsa]:
        r"""Return two related hyperbolic series.

        :math:`((\operatorname{sinhc}(\sqrt{x}) - 1) / x,
        (\cosh(\sqrt{x}) - 1) / x)`.
        """
        return self._two_output_unary_op('mad_tpsa_sincoshmq')

    def erf(self) -> Tpsa:
        """Return the error function of this series."""
        return self._unary_op('mad_tpsa_erf')

    def erfc(self) -> Tpsa:
        """Return the complementary error function of this series."""
        return self._unary_op('mad_tpsa_erfc')

    def erfcx(self) -> Tpsa:
        """Return the scaled complementary error function of this series."""
        return self._unary_op('mad_tpsa_erfcx')

    def erfi(self) -> Tpsa:
        """Return the imaginary error function of this series."""
        return self._unary_op('mad_tpsa_erfi')

    def wofz(self) -> ComplexTpsa:
        """Return the complex-valued Faddeeva function for this series."""
        from .complex_tpsa import ComplexTpsa

        return ComplexTpsa.from_tpsa(self).wofz()

    def wofz_real(self) -> Tpsa:
        """Return the real-valued Faddeeva function for this series (MAD-NG's ``wf``).

        For complex output use ``scipy.special.wofz`` of manually promote the TPSA
        to complex with (``ComplexTpsa.from_tpsa``) and then call its ``wofz``.
        """
        return self._unary_op('mad_tpsa_wf')

    def atan2(self, other: Tpsa | SupportsFloat) -> Tpsa:
        """Return ``atan2(self, other)``."""
        other = self._coerce_operand(other)
        return self._binary_op(other, 'mad_tpsa_atan2')

    def hypot(self, other: Tpsa | SupportsFloat) -> Tpsa:
        r"""Return :math:`\sqrt{\mathrm{self}^2 + \mathrm{other}^2}`."""
        other = self._coerce_operand(other)
        return self._binary_op(other, 'mad_tpsa_hypot')

    def hypot3(self, other: Tpsa | SupportsFloat, third: Tpsa | SupportsFloat) -> Tpsa:
        r"""Return :math:`\sqrt{\mathrm{self}^2 + \mathrm{other}^2 + \mathrm{third}^2}`."""
        other = self._coerce_operand(other)
        third = self._coerce_operand(third)
        if self.const_part == other.const_part == third.const_part == 0:
            message = 'At least one nonzero constant coefficient is required in hypot3'
            raise TpsaError(message)
        result = self.descriptor.zero()
        lib.mad_tpsa_hypot3(self._ptr, other._ptr, third._ptr, result._ptr)
        return result

    def __array_function__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        """Map supported NumPy functions to matching TPSA operations."""
        if func is np.sinc and args == (self,) and not kwargs:
            # We use mathematics convention, but NumPy prefers the DSP one (normalised sinc)
            return (np.pi * self).sinc()
        return NotImplemented
