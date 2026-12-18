"""Complex truncated power series objects.

``ComplexTpsa`` stores complex coefficients in a
:class:`~madng_tpsa.Descriptor`-defined algebraic space. It mirrors the real
TPSA API where operations are defined for complex series.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, SupportsComplex, SupportsFloat

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from typing import Any, Literal

    from ._typing import DerivativeDirection, DerivativeSpec
    from .descriptor import Descriptor
    from .map import TpsaMap

import operator
from numbers import Integral

import numpy as np

from . import _cffi
from ._cffi import ffi, lib
from ._poisson import normalise_pair_factors
from ._tpsa_base import _TpsaBase
from .descriptor import _NativeDescriptor
from .tpsa import Tpsa


class ComplexTpsa(_TpsaBase[complex, SupportsFloat | SupportsComplex]):
    """A complex truncated power series on a :class:`Descriptor`.

    Scalar TPSAs are mutable and own their native coefficient allocation.
    Assignment to another Python name or insertion into a tensor does not
    copy that allocation. ``const_part``, ``set()``, ``update()`` and
    ``clear()`` modify the scalar itself and are visible through all aliases.
    Use ``copy()``, ``copy.copy()`` or ``copy.deepcopy()`` for an independent
    scalar with the same descriptor.
    """

    __slots__ = ('_descriptor', '_ptr', '__weakref__')

    _UFUNC_DISPATCH = _TpsaBase._UFUNC_DISPATCH | {
        np.conjugate: operator.methodcaller('conjugate'),
    }

    def __init__(
        self,
        descriptor: Descriptor,
        truncation_order: int | None = None,
    ) -> None:
        """Create a zero complex series on ``descriptor``."""
        if truncation_order is None:
            truncation_order = lib.mad_tpsa_dflt
        else:
            truncation_order = self._validate_degree(truncation_order, descriptor.order)
        self._descriptor = descriptor
        self._ptr = lib.mad_ctpsa_newd(descriptor.ptr, truncation_order)
        descriptor._complex_tpsas[int(ffi.cast('uintptr_t', self._ptr))] = self

    @classmethod
    def from_ptr(
        cls, ptr: Any, descriptor: Descriptor | None = None, *, become_owner: bool = False
    ) -> ComplexTpsa:
        """Retrieve an existing TPSA or adopt an unwrapped native allocation.

        An existing wrapper is returned regardless of the number of labelled
        descriptors sharing its native descriptor.

        For an unknown pointer, become_owner=True transfers ownership on success.
        An explicit labelled descriptor is required in that case.

        Parameters
        ----------
        ptr:
            Raw CFFI complex TPSA pointer.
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
        native_desc_ptr = lib.mad_ctpsa_desc(ptr)
        native_desc = _NativeDescriptor.lookup(native_desc_ptr)
        existing = None if native_desc is None else native_desc.complex_tpsas.get(key)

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
        descriptor._owner.complex_tpsas[key] = result
        return result

    @classmethod
    def from_tpsa(cls, real: Tpsa, imag: Tpsa | None = None) -> ComplexTpsa:
        """Promote real and optional imaginary TPSAs to a complex TPSA."""
        if not isinstance(real, Tpsa) or (imag is not None and not isinstance(imag, Tpsa)):
            message = 'Real and imaginary parts must be real TPSAs'
            raise TypeError(message)
        if imag is not None:
            real._check_compatible(imag)
        result_order = (
            real.truncation_order
            if imag is None
            else max(real.truncation_order, imag.truncation_order)
        )
        result = cls(real.descriptor, truncation_order=result_order)
        # MAD-NG accepts NULL for an absent imaginary part.
        lib.mad_ctpsa_cplx(real.ptr, ffi.NULL if imag is None else imag.ptr, result.ptr)
        return result

    def __del__(self) -> None:
        # The underlying object, or the library might have already been released,
        # if not release the handle now.
        ptr = getattr(self, '_ptr', None)
        if ptr is not None:
            self._ptr = None
            native_lib = getattr(_cffi, 'lib', None)
            if native_lib is not None:
                native_lib.mad_ctpsa_del(ptr)

    @property
    def ptr(self) -> Any:
        """Borrow the native TPSA pointer; keep this scalar alive while using it.

        Do not free it or adopt it into another owning wrapper. Native writes
        mutate this scalar and all aliases, including tensor components.
        """
        return self._ptr

    @property
    def descriptor(self) -> Descriptor:
        """Descriptor that defines this series' algebraic space."""
        return self._descriptor

    @property
    def truncation_order(self) -> int:
        """Maximum order stored by this series."""
        highest_non_zero_order = False
        return lib.mad_ctpsa_ord(self._ptr, highest_non_zero_order)

    @property
    def degree(self) -> int:
        """Highest order currently containing a non-zero coefficient."""
        highest_non_zero_order = True
        return lib.mad_ctpsa_ord(self._ptr, highest_non_zero_order)

    @property
    def const_part(self) -> complex:
        """Constant coefficient of the series."""
        return self._geti(0)

    @const_part.setter
    def const_part(self, value: SupportsFloat | SupportsComplex) -> None:
        """Mutate this scalar's constant coefficient, including all its aliases."""
        self._seti(0, complex(value))

    def _geti(self, index: int) -> complex:
        value = ffi.new('double _Complex*')
        lib.mad_ctpsa_geti_r(self._ptr, index, value)
        return complex(value[0])

    def get(self, monomial: Iterable[int]) -> complex:
        """Return the coefficient for ``monomial``."""
        monomial_orders = list(monomial)
        self._check_monomial(monomial_orders)
        monomial_arr = ffi.new('unsigned char[]', monomial_orders)
        value = ffi.new('double _Complex*')
        lib.mad_ctpsa_getm_r(self._ptr, len(monomial_orders), monomial_arr, value)
        return complex(value[0])

    def _seti(self, index: int, value: complex) -> None:
        lib.mad_ctpsa_seti_r(self._ptr, index, 0.0, 0.0, value.real, value.imag)

    def set(self, monomial: Iterable[int], value: SupportsFloat | SupportsComplex) -> None:
        """Set the coefficient for ``monomial``."""
        monomial_orders = list(monomial)
        self._check_monomial(monomial_orders)
        monomial_arr = ffi.new('unsigned char[]', monomial_orders)
        coefficient = complex(value)
        lib.mad_ctpsa_setm_r(
            self._ptr,
            len(monomial_orders),
            monomial_arr,
            0.0,
            0.0,
            coefficient.real,
            coefficient.imag,
        )

    def monomial_coeffs(self, tol: float = 1e-14) -> dict[tuple[int, ...], complex]:
        """Return stored coefficients with magnitude greater than ``tol``."""
        monomial_len = self.descriptor.monomial_length
        monomial_arr = ffi.new('unsigned char[]', monomial_len)
        coefficient = ffi.new('double _Complex*')
        coefficients: dict[tuple[int, ...], complex] = {}

        index = -1
        while (
            index := lib.mad_ctpsa_cycle(self._ptr, index, monomial_len, monomial_arr, coefficient)
        ) >= 0:
            value = complex(coefficient[0])
            if abs(value) > tol:
                coefficients[tuple(monomial_arr)] = value
        return coefficients

    def homogeneous(self, degree: int, *, wrt: str | tuple[str, ...] = 'all') -> ComplexTpsa:
        """Select combined ('all'), phase-space ('vars'), or parameter degree.

        A tuple of argument names selects their summed degree.

        Grouped selection retains the original total allocation order because
        the selected terms can have a higher combined degree.
        """
        if wrt != 'all':
            return self._homogeneous_grouped(degree, wrt)
        degree = self._validate_degree(degree, self.truncation_order)
        result = self.descriptor.complex_zero(order=degree)
        lib.mad_ctpsa_getord(self._ptr, result._ptr, degree)
        return result

    def truncate(self, degree: int) -> ComplexTpsa:
        """Return the ComplexTpsa truncated through `degree`."""
        degree = self._validate_degree(degree, self.truncation_order)
        result = self.descriptor.complex_zero(order=degree)
        lib.mad_ctpsa_cutord(self._ptr, result._ptr, degree + 1)
        return result

    def clear_order(self, degree: int) -> ComplexTpsa:
        """Return a copy with homogeneous degree `degree` removed."""
        degree = self._validate_degree(degree, self.truncation_order)
        result = self.copy()
        lib.mad_ctpsa_clrord(result._ptr, degree)
        return result

    def is_zero(self) -> bool:
        """Return whether this series has no non-zero coefficients."""
        return bool(lib.mad_ctpsa_isnul(self._ptr))

    def is_constant(self) -> bool:
        """Return whether this series has no non-constant coefficients."""
        return bool(lib.mad_ctpsa_isval(self._ptr))

    def clear(self) -> None:
        """Set all coefficients to zero in place."""
        lib.mad_ctpsa_clear(self._ptr)

    def grad(self) -> list[complex]:
        """First-order coefficients for the descriptor variables."""
        return self.linear_coefficients.tolist()

    def param_grad(self) -> list[complex]:
        """First-order coefficients for the descriptor parameters."""
        return self.linear_param_coefficients.tolist()

    def copy(self) -> ComplexTpsa:
        """Return an independent copy of this series."""
        result = self.descriptor.complex_zero(order=self.truncation_order)
        lib.mad_ctpsa_copy(self._ptr, result._ptr)
        return result

    def real(self) -> Tpsa:
        """Return the real part as a real TPSA."""
        result = self.descriptor.zero()
        lib.mad_ctpsa_real(self._ptr, result._ptr)
        return result

    def imag(self) -> Tpsa:
        """Return the imaginary part as a real TPSA."""
        result = self.descriptor.zero()
        lib.mad_ctpsa_imag(self._ptr, result._ptr)
        return result

    def integrate(self, wrt: DerivativeDirection) -> ComplexTpsa:
        """Return the formal integral with respect to ``wrt``.

        Parameters
        ----------
        wrt
            May be a label, a 1-based variable/parameter index, or a TPSA identity
            variable with exactly one first-order monomial of coefficient 1. See
            :meth:`_resolve_single_monomial` for accepted inputs.
        """
        result = self.descriptor.complex_zero(order=self.truncation_order)
        lib.mad_ctpsa_integ(self._ptr, result._ptr, self._integration_index(wrt))
        return result

    def derivative(self, *wrt: DerivativeSpec, orders: Sequence[int] | None = None) -> ComplexTpsa:
        """Differentiate along one or more directions, optionally with multiplicities.

        Examples: ``f.derivative(('k', 2), 'q')`` or
        ``f.derivative(orders=(1, 0, 2))``. Direction indices are 1-based.
        """
        from ._derivatives import resolve_derivative_orders

        return self._derivative_from_orders(
            resolve_derivative_orders(self.descriptor, *wrt, orders=orders)
        )

    def _derivative_from_orders(self, orders: tuple[int, ...]) -> ComplexTpsa:
        """Differentiate using an already validated exponent vector."""
        if sum(orders) > self.truncation_order or not self.descriptor.is_valid_monomial(orders):
            return self.descriptor.complex_zero(order=self.truncation_order)
        if any(orders[self.descriptor.num_vars :]):
            # Native multi-index derivatives omit parameter multiplicities.
            current: ComplexTpsa = self
            for index, multiplicity in enumerate(orders, start=1):
                for _ in range(multiplicity):
                    result = self.descriptor.complex_zero(order=self.truncation_order)
                    lib.mad_ctpsa_deriv(current._ptr, result._ptr, index)
                    current = result
            return current

        result = self.descriptor.complex_zero(order=self.truncation_order)
        monomial_arr = ffi.new('unsigned char[]', orders)
        lib.mad_ctpsa_derivm(self._ptr, result._ptr, len(orders), monomial_arr)
        return result

    def poisson_bracket(
        self,
        other: ComplexTpsa,
        num_pairs: Literal['all'] | int = 'all',
        *,
        pair_factors: Sequence[float | complex] | None = None,
    ) -> ComplexTpsa:
        """Return the Poisson bracket over the selected variable pairs.

        ``pair_factors`` gives one constant, nonzero multiplier per selected
        pair, in descriptor order. By default all factors are one. For the
        unnormalised MAD-NG phasors (q+ip, q-ip), use -2j for each phasor pair.
        Parameters are not paired.
        """
        self._check_compatible(other)
        if num_pairs == 'all':
            c_num_vars = 0
        elif isinstance(num_pairs, int) and not isinstance(num_pairs, bool):
            c_num_vars = 2 * num_pairs
            if not 0 < c_num_vars <= self.descriptor.num_vars:
                raise ValueError(
                    f'Parameter num_pairs must satisfy 0 < 2 * num_pairs <= '
                    f'{self.descriptor.num_vars}'
                )
        else:
            message = "Parameter num_pairs must be 'all' or an integer"
            raise ValueError(message)

        factors = None
        if pair_factors is not None:
            n = (c_num_vars or self.descriptor.num_vars) // 2
            factors = normalise_pair_factors(pair_factors, n)
            c_num_vars = 2 * n
            if not factors:
                return self.descriptor.complex_zero()
            if any(factor != factors[0] for factor in factors[1:]):
                result = self.descriptor.complex_zero()
                for i, factor in enumerate(factors):
                    q, p = 2 * i + 1, 2 * i + 2
                    result += factor * (
                        self.derivative(q) * other.derivative(p)
                        - self.derivative(p) * other.derivative(q)
                    )
                return result

        result = self.descriptor.complex_zero()
        lib.mad_ctpsa_poisbra(self._ptr, other._ptr, result._ptr, c_num_vars)
        if factors is not None and factors[0] != 1:
            return result * factors[0]
        return result

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ComplexTpsa) and self.equals(other)

    def equals(self, other: ComplexTpsa, tol: SupportsFloat = 0.0) -> bool:
        """Return whether this and ``other`` have matching coefficients."""
        if not self._compatible(other):
            return False
        return bool(lib.mad_ctpsa_equ(self._ptr, other._ptr, float(tol)))

    def _binary_op(self, other: ComplexTpsa | Tpsa, function_name: str) -> ComplexTpsa:
        self._check_compatible(other)
        result = self.descriptor.complex_zero()
        function = ffi.addressof(lib, function_name)
        status = lib.madng_tpsa_protected_binary_call(function, self._ptr, other._ptr, result._ptr)
        if status:
            self._raise_mad_error()
        return result

    def _unary_op(self, function_name: str) -> ComplexTpsa:
        result = self.descriptor.complex_zero()
        function = ffi.addressof(lib, function_name)
        status = lib.madng_tpsa_protected_unary_call(function, self._ptr, result._ptr)
        if status:
            self._raise_mad_error()
        return result

    def __add__(self, other: ComplexTpsa | Tpsa | SupportsFloat | SupportsComplex) -> ComplexTpsa:
        if isinstance(other, ComplexTpsa):
            return self._binary_op(other, 'mad_ctpsa_add')

        if isinstance(other, Tpsa):
            return self._binary_op(other, 'mad_ctpsa_addt')

        if isinstance(other, (SupportsFloat, SupportsComplex)):
            return self._axpb(1.0, complex(other))

        return NotImplemented

    __radd__ = __add__

    def __sub__(self, other: ComplexTpsa | Tpsa | SupportsFloat | SupportsComplex) -> ComplexTpsa:
        if isinstance(other, ComplexTpsa):
            return self._binary_op(other, 'mad_ctpsa_sub')

        if isinstance(other, Tpsa):
            return self._binary_op(other, 'mad_ctpsa_subt')

        if isinstance(other, (SupportsFloat, SupportsComplex)):
            return self._axpb(1.0, -complex(other))

        return NotImplemented

    def __rsub__(self, other: Tpsa | SupportsFloat | SupportsComplex) -> ComplexTpsa:
        if isinstance(other, Tpsa):
            self._check_compatible(other)
            result = self.descriptor.complex_zero()
            self._protected_binary(other, self, result, 'mad_ctpsa_tsub')
            return result

        if isinstance(other, (SupportsFloat, SupportsComplex)):
            return self._axpb(-1.0, complex(other))

        return NotImplemented

    def __mul__(self, other: ComplexTpsa | Tpsa | SupportsFloat | SupportsComplex) -> ComplexTpsa:
        if isinstance(other, ComplexTpsa):
            return self._binary_op(other, 'mad_ctpsa_mul')

        if isinstance(other, Tpsa):
            return self._binary_op(other, 'mad_ctpsa_mult')

        if isinstance(other, (SupportsFloat, SupportsComplex)):
            return self._scale(complex(other))

        return NotImplemented

    __rmul__ = __mul__

    def __truediv__(
        self, other: ComplexTpsa | Tpsa | SupportsFloat | SupportsComplex
    ) -> ComplexTpsa:
        if isinstance(other, ComplexTpsa):
            return self._binary_op(other, 'mad_ctpsa_div')

        if isinstance(other, Tpsa):
            return self._binary_op(other, 'mad_ctpsa_divt')

        if isinstance(other, (SupportsFloat, SupportsComplex)):
            value = complex(other)
            if value == 0:
                message = 'Division by zero scalar'
                raise ZeroDivisionError(message)
            result = self.descriptor.complex_zero()
            lib.mad_ctpsa_divn_r(self._ptr, value.real, value.imag, result._ptr)
            return result

        return NotImplemented

    def __rtruediv__(self, other: Tpsa | SupportsFloat | SupportsComplex) -> ComplexTpsa:
        if isinstance(other, Tpsa):
            self._check_compatible(other)
            result = self.descriptor.complex_zero()
            self._protected_binary(other, self, result, 'mad_ctpsa_tdiv')
            return result

        if isinstance(other, (SupportsFloat, SupportsComplex)):
            if self.const_part == 0:
                message = 'Cannot divide by a CTPSA with zero constant part'
                raise ZeroDivisionError(message)
            value = complex(other)
            result = self.descriptor.complex_zero()
            lib.mad_ctpsa_inv_r(self._ptr, value.real, value.imag, result._ptr)
            return result

        return NotImplemented

    def __pow__(
        self, other: ComplexTpsa | Tpsa | SupportsFloat | SupportsComplex | TpsaMap
    ) -> ComplexTpsa:
        from .composition import compose
        from .map import TpsaMap

        if isinstance(other, TpsaMap):
            result = compose(self, other)
            assert isinstance(result, ComplexTpsa)
            return result
        if isinstance(other, ComplexTpsa):
            return self._binary_op(other, 'mad_ctpsa_pow')

        if isinstance(other, Tpsa):
            return self._binary_op(other, 'mad_ctpsa_powt')

        if isinstance(other, Integral):
            exponent = int(other)
            if exponent < 0 and self.const_part == 0:
                message = 'Negative power requires a nonzero constant coefficient'
                raise ZeroDivisionError(message)
            result = self.descriptor.complex_zero()
            lib.mad_ctpsa_powi(self._ptr, exponent, result._ptr)
            return result

        if isinstance(other, (SupportsFloat, SupportsComplex)):
            value = complex(other)
            if (
                value.imag == 0
                and float(value.real).is_integer()
                and -(2**31) <= value.real < 2**31
            ):
                return self ** int(value.real)
            if self.const_part == 0:
                message = 'Noninteger complex powers require a nonzero constant coefficient'
                raise ValueError(message)
            result = self.descriptor.complex_zero()
            lib.mad_ctpsa_pown_r(self._ptr, value.real, value.imag, result._ptr)
            return result

        return NotImplemented

    def __rpow__(self, other: Tpsa | SupportsFloat | SupportsComplex) -> ComplexTpsa:
        if isinstance(other, Tpsa):
            self._check_compatible(other)
            result = self.descriptor.complex_zero()
            self._protected_binary(other, self, result, 'mad_ctpsa_tpow')
            return result

        if isinstance(other, (SupportsFloat, SupportsComplex)):
            base = complex(other)
            if base == 0:
                message = 'A complex scalar base must be nonzero for a TPSA exponent'
                raise ValueError(message)
            return (self * np.log(base)).exp()

        return NotImplemented

    def __neg__(self) -> ComplexTpsa:
        return self._scale(-1.0)

    def __pos__(self) -> ComplexTpsa:
        return self.copy()

    def _axpb(self, scale: complex, offset: complex) -> ComplexTpsa:
        result = self.descriptor.complex_zero()
        lib.mad_ctpsa_axpb_r(
            scale.real, scale.imag, self._ptr, offset.real, offset.imag, result._ptr
        )
        return result

    def _scale(self, value: complex) -> ComplexTpsa:
        result = self.descriptor.complex_zero()
        lib.mad_ctpsa_scl_r(self._ptr, value.real, value.imag, result._ptr)
        return result

    def conjugate(self) -> ComplexTpsa:
        """Return the complex conjugate of this series."""
        return self._unary_op('mad_ctpsa_conj')

    def norm(self) -> float:
        """Return the sum of magnitudes of the stored coefficients."""
        return lib.mad_ctpsa_nrm(self._ptr)

    def unit(self) -> ComplexTpsa:
        """Return this series normalised by the magnitude of its constant part."""
        if self.const_part == 0:
            message = 'Cannot normalise a CTPSA with zero constant part'
            raise ZeroDivisionError(message)
        return self._unary_op('mad_ctpsa_unit')

    def sqrt(self) -> ComplexTpsa:
        """Return the square root of this series."""
        return self._unary_op('mad_ctpsa_sqrt')

    def exp(self) -> ComplexTpsa:
        """Return the exponential of this series."""
        return self._unary_op('mad_ctpsa_exp')

    def log(self) -> ComplexTpsa:
        """Return the natural logarithm of this series."""
        return self._unary_op('mad_ctpsa_log')

    def sin(self) -> ComplexTpsa:
        """Return the sine of this series."""
        return self._unary_op('mad_ctpsa_sin')

    def cos(self) -> ComplexTpsa:
        """Return the cosine of this series."""
        return self._unary_op('mad_ctpsa_cos')

    def tan(self) -> ComplexTpsa:
        """Return the tangent of this series."""
        return self._unary_op('mad_ctpsa_tan')

    def sinh(self) -> ComplexTpsa:
        """Return the hyperbolic sine of this series."""
        return self._unary_op('mad_ctpsa_sinh')

    def cosh(self) -> ComplexTpsa:
        """Return the hyperbolic cosine of this series."""
        return self._unary_op('mad_ctpsa_cosh')

    def tanh(self) -> ComplexTpsa:
        """Return the hyperbolic tangent of this series."""
        return self._unary_op('mad_ctpsa_tanh')

    def asin(self) -> ComplexTpsa:
        """Return the inverse sine of this series."""
        return self._unary_op('mad_ctpsa_asin')

    def acos(self) -> ComplexTpsa:
        """Return the inverse cosine of this series."""
        return self._unary_op('mad_ctpsa_acos')

    def atan(self) -> ComplexTpsa:
        """Return the inverse tangent of this series."""
        return self._unary_op('mad_ctpsa_atan')

    def asinh(self) -> ComplexTpsa:
        """Return the inverse hyperbolic sine of this series."""
        return self._unary_op('mad_ctpsa_asinh')

    def acosh(self) -> ComplexTpsa:
        """Return the inverse hyperbolic cosine of this series."""
        return self._unary_op('mad_ctpsa_acosh')

    def atanh(self) -> ComplexTpsa:
        """Return the inverse hyperbolic tangent of this series."""
        return self._unary_op('mad_ctpsa_atanh')

    def erf(self) -> ComplexTpsa:
        """Return the error function of this series."""
        return self._unary_op('mad_ctpsa_erf')

    def erfc(self) -> ComplexTpsa:
        """Return the complementary error function of this series."""
        return self._unary_op('mad_ctpsa_erfc')

    def erfcx(self) -> ComplexTpsa:
        """Return the scaled complementary error function of this series."""
        return self._unary_op('mad_ctpsa_erfcx')

    def erfi(self) -> ComplexTpsa:
        """Return the imaginary error function of this series."""
        return self._unary_op('mad_ctpsa_erfi')

    def wofz(self) -> ComplexTpsa:
        """Return the Faddeeva function of this series."""
        return self._unary_op('mad_ctpsa_wf')

    def _protected_binary(
        self,
        left: ComplexTpsa | Tpsa,
        right: ComplexTpsa | Tpsa,
        result: ComplexTpsa,
        function_name: str,
    ) -> None:
        function = ffi.addressof(lib, function_name)
        status = lib.madng_tpsa_protected_binary_call(function, left._ptr, right._ptr, result._ptr)
        if status:
            self._raise_mad_error()
