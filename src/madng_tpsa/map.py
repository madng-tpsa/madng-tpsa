"""Map operations for MAD-NG TPSA series.

The native MAD-NG library represents a map as an array of TPSA pointers rather
than as a separate C object. This module provides a small Python container
around such an array, and adds map operations as methods to it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ._typing import (
        ArraySequence,
        NormDefinition,
        Scalar,
        SelectionValue,
        SubstitutionGroup,
        TpsaSeries,
    )
    from .descriptor import Descriptor
    from .tpsa import Tpsa

from collections import defaultdict
from numbers import Integral

import numpy as np

from ._cffi import ffi, lib
from ._typing import TpsaSeriesT
from .complex_tpsa import ComplexTpsa
from .tensor import TpsaTensor, _align_descriptors
from .tpsa import Tpsa
from .vector import TpsaVector, TpsaVectorField


def symplectic_unit_matrix(n: int) -> np.ndarray:
    """Canonical symplectic matrix for n phase-space variables."""
    if n <= 0 or n % 2:
        err_mess = 'Phase-space dimension must be positive and even.'
        raise ValueError(err_mess)

    s2 = np.array([[0, 1], [-1, 0]])
    return np.kron(np.eye(n // 2), s2)


def symplectic_unit_tensor(n: int, descriptor: Descriptor) -> TpsaTensor:
    """Canonical symplectic tensor for n phase-space variables."""
    s = symplectic_unit_matrix(n)
    return TpsaTensor(
        [[descriptor.constant(float(value)) for value in row] for row in s], copy=False
    )


def _symplectic_form(n, pair_factors):
    # The Poisson tensor is P = diag(f_i J). Preserve -P^{-1}, which
    # reduces to the existing canonical convention when all f_i == 1.
    from ._poisson import normalise_pair_factors

    form = symplectic_unit_matrix(n)
    if pair_factors is not None:
        factors = normalise_pair_factors(pair_factors, n // 2)
        form = form / np.repeat(np.asarray(factors), 2)[:, None]
    return form


def _matrix_norm(matrix: np.ndarray, norm: NormDefinition):
    finite = np.all(np.isfinite(matrix), axis=(-2, -1))
    # In particular, do not pass NaN/Inf to an SVD for the spectral norm.
    safe = np.where(finite[..., None, None], matrix, 0)
    if norm == 'max_abs':
        value = np.max(np.abs(safe), axis=(-2, -1))
    elif norm in ('frobenius', 'relative_frobenius', 'spectral'):
        value = np.linalg.norm(safe, ord=2 if norm == 'spectral' else 'fro', axis=(-2, -1))
        if norm == 'relative_frobenius':
            value = value / np.sqrt(matrix.shape[-1])
    else:
        err_mess = f'Unknown matrix norm: {norm!r}'
        raise ValueError(err_mess)
    result = np.where(finite & np.isfinite(value), value, np.inf)
    return float(result) if result.ndim == 0 else result


class TpsaMap(TpsaVector[TpsaSeriesT]):
    """A coordinate transformation represented by TPSAs.

    A map associates a new coordinate vector with each point in
    phase space. Its components are interpreted as coordinate
    transformation functions.

    Unlike `TpsaVector`, scalar values represent offsets from
    the corresponding identity coordinates, rather than constant
    polynomials. Unspecified components retain their identity
    values.

    The constructor syntax and ownership rules are inherited from `TpsaVector`.
    Supplied components are copied by default. Pass copy=False to share
    them. All coefficient and component assignments preserve native pointers.

    Examples
    --------
    Construct an identity map:

    >>> from madng_tpsa import Descriptor, TpsaMap
    >>> d = Descriptor(
    ...     var_names=('x', 'px', 'y', 'py'),
    ...     param_names=('k',),
    ...     order=4,
    ... )
    >>> M = TpsaMap(d)

    Mix TPSAs and scalar offsets:

    >>> x, px, y, py = d.vars()
    >>> M = TpsaMap([x, 0, 0.2, -0.1])

    This represents (x, px, y + 0.2, py - 0.1), not
    (x, 0, 0.2, -0.1).

    Specify scalar offsets by name:

    >>> M = TpsaMap(descriptor=d, x=0.1, px=-0.2)

    This represents (x + 0.1, px - 0.2, y, py).

    See Also
    --------
    TpsaVector : General TPSA-valued vectors.
    TpsaVectorField : Infinitesimal generators of transformations.
    """

    __slots__ = ('_params',)
    _params: tuple[TpsaSeries, ...] | None

    # ===================================
    # === Construction and Access API ===
    # ===================================

    @staticmethod
    def _scalar_component(
        descriptor: Descriptor, index: int | str, value: Scalar
    ) -> Tpsa | ComplexTpsa:
        """Distinguish default behaviour for TpsaMap (identity) and TpsaVector (zero)."""
        return descriptor.var(index, value)

    def __init__(
        self,
        components: Descriptor | ArraySequence[Scalar | TpsaSeriesT] | None = None,
        descriptor: Descriptor | None = None,
        *,
        copy: bool = True,
        **named_components: Scalar | TpsaSeriesT,
    ) -> None:
        super().__init__(
            components=components, descriptor=descriptor, copy=copy, **named_components
        )  # type: ignore
        # Tracking and numerical coefficient extraction never need parameter
        # identities. Allocate them only for native symbolic map operations.
        self._params = None

    @classmethod
    def from_matrix(cls, matrix, descriptor: Descriptor, *, offset=None, order=None):
        """Construct the affine map z -> matrix @ z + offset on descriptor.

        Use descriptor variable order for rows and columns. Parameters remain
        external arguments; no parameter coefficients are introduced.
        """
        n = descriptor.num_vars
        matrix = np.asarray(matrix)
        offset = np.zeros(n) if offset is None else np.asarray(offset)
        if matrix.shape != (n, n) or offset.shape != (n,):
            message = f'Expected matrix shape {(n, n)} and offset shape {(n,)}'
            raise ValueError(message)
        if matrix.dtype.kind not in 'biufc' or offset.dtype.kind not in 'biufc':
            message = 'Matrix and offset must contain numerical scalars'
            raise TypeError(message)
        if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(offset)):
            message = 'Matrix and offset must be finite'
            raise ValueError(message)
        if order is None:
            order = descriptor.order
        if isinstance(order, (bool, np.bool_)) or not isinstance(order, Integral):
            message = 'Map order must be an integer'
            raise TypeError(message)
        if not 1 <= order <= descriptor.order:
            message = 'Map order must be between 1 and descriptor.order'
            raise ValueError(message)
        zero = (
            descriptor.complex_zero
            if np.iscomplexobj(matrix) or np.iscomplexobj(offset)
            else descriptor.zero
        )
        result = cls([zero(order=int(order)) for _ in range(n)], copy=False)
        result.linear_coefficients = matrix
        result.const_part = offset
        return result

    # ==================
    # === Attributes ===
    # ==================

    @property
    def pointer_array_with_params(self) -> ffi.CData:
        """Borrow pointers to the map outputs and internal parameter identities.

        The array does not own the TPSAs. Keep the map alive, reacquire after
        component replacement, and do not retain, modify or free its entries.
        Treat the appended parameter identities as read-only: native writes
        would corrupt subsequent symbolic map operations.
        """
        params = self._params
        if params is None:
            params = tuple(self.descriptor.params())
            if self.is_complex:
                params = tuple(ComplexTpsa.from_tpsa(t) for t in params)
            self._params = params
        return ffi.new('void*[]', [t.ptr for t in (*self.flat, *params)])

    # ======================
    # === Map Operations ===
    # ======================

    def __rpow__(self, other):
        """Experimental composition of a scalar observable with this map."""
        from .composition import compose

        if not isinstance(other, (Tpsa, ComplexTpsa, TpsaTensor)):
            return NotImplemented
        return compose(other, self)

    def non_symplectic_residual(
        self,
        var_values: Sequence[Scalar] | np.ndarray | None = None,
        *,
        param_values: Sequence[Scalar] | np.ndarray | None = None,
        norm: NormDefinition = 'max_abs',
        pair_factors: Sequence[float | complex] | None = None,
    ) -> float | np.ndarray:
        """Norm of J.T @ S @ J - S, independently at each broadcast point.

        ``pair_factors`` defines the same Poisson tensor as ``exp_poisson``.
        S is its negative inverse. Nonfinite numerical residuals give infinity;
        nonfinite stored coefficients raise ValueError.
        """
        if any(not np.all(np.isfinite(t._coefficient_array())) for t in self.flat):
            message = 'Map contains nonfinite coefficients'
            raise ValueError(message)
        ss = _symplectic_form(self.num_vars, pair_factors)
        jj = self.evaluate_jacobian(var_values=var_values, param_values=param_values)
        with np.errstate(over='ignore', invalid='ignore'):
            res = np.swapaxes(jj, -1, -2) @ ss @ jj - ss
            return _matrix_norm(res, norm)

    def non_symplectic_coeffs_by_degree(
        self,
        norm: NormDefinition = 'max_abs',
        *,
        show_params: bool | None = None,
        pair_factors: Sequence[float | complex] | None = None,
    ) -> tuple[dict[int | tuple[int, int], float], dict[int | tuple[int, int], tuple[int, ...]]]:
        """Maximum coefficient-matrix norm through the lowest active order minus one.

        ``pair_factors`` defines the same Poisson tensor as ``exp_poisson``.
        Reject nonfinite stored coefficients rather than silently dropping them.
        """
        n = self.num_vars
        ss = _symplectic_form(n, pair_factors)
        _matrix_norm(ss, norm)  # Validate norm even for an identically zero residual.
        if any(not np.all(np.isfinite(t._coefficient_array())) for t in self.flat):
            message = 'Map contains nonfinite coefficients'
            raise ValueError(message)
        order = int(np.min(self.truncation_orders))
        if order < 1:
            message = 'Formal symplecticity requires at least first-order components'
            raise ValueError(message)
        jj = self.jacobian()
        res = (jj.T @ ss @ jj - ss).truncate(order - 1)
        if any(not np.all(np.isfinite(t._coefficient_array())) for t in res.flat):
            message = 'Symplectic residual contains nonfinite coefficients'
            raise ValueError(message)

        # One numerical matrix for each monomial.
        dtype = complex if res.is_complex else float
        matrices = {}

        for idx, component in enumerate(res.flat):
            i, j = divmod(idx, n)
            for mono, coeff in component.monomial_coeffs(tol=0).items():
                if mono not in matrices:
                    matrices[mono] = np.zeros((n, n), dtype=dtype)
                matrices[mono][i, j] = coeff

        if show_params is None:
            show_params = self.num_params > 0
        result = defaultdict(float)
        worst_monomials = {}
        for monomial, matrix in matrices.items():
            degree = (sum(monomial[:n]), sum(monomial[n:])) if show_params else sum(monomial[:n])
            error = _matrix_norm(matrix, norm)
            if error > result[degree]:
                result[degree] = error
                worst_monomials[degree] = monomial

        return dict(sorted(result.items())), worst_monomials

    def _composition_operand(self) -> TpsaMap:
        """Return the coordinate-map view used by functional composition.

        Downstream subclasses carrying non-map metadata (e.g. ParticlesTpsa)
        can override this to return a plain map without that metadata.
        """
        return self

    def composition_power(self, n: int, *, full_order: bool = True) -> TpsaMap:
        """Return the right-associated n-fold composition (n >= 0).

        Each binary step uses the descriptor order by default. With
        full_order=False, preserve outer active orders. Zero returns the
        identity; one returns an independent copy without changing its order.
        The grouping is significant for translated or differently truncated maps.
        Use binary exponentiation only when the truncation ideal is invariant
        under substitution (up to floating-point roundoff).
        """
        from .composition import _compose_pair, _warn_order_mismatch

        if isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral):
            error_message = 'Composition exponent must be an integer'
            raise TypeError(error_message)
        if n < 0:
            error_message = 'Composition exponent must be non-negative'
            raise ValueError(error_message)
        base = self._composition_operand()
        if n == 0:
            identity = base._new_like(base.descriptor.vars())
            return identity.to_complex() if base.is_complex else identity
        if n == 1:
            return base.copy()
        _warn_order_mismatch(base)
        initial = base
        if full_order and np.any(base.truncation_orders != base.descriptor.order):
            initial = base.change_descriptor(
                base.descriptor, truncation_order=base.descriptor.order
            )
        # Total-degree truncation is invariant under centred substitution.
        # Parameter identities preserve parameter caps; variable-specific
        # caps need not survive mixing of coordinates. Only regroup powers
        # when the effective uniform order and caps make it safe.
        order = int(initial.truncation_orders[0])
        can_square = (
            np.all(initial.truncation_orders == order)
            and np.all(initial.const_part == 0)
            and all(cap >= order for cap in initial.descriptor.max_orders[: initial.num_vars])
        )
        if can_square:
            power = initial
            result = None
            while n:
                if n & 1:
                    result = (
                        power
                        if result is None
                        else _compose_pair(power, result, full_order=full_order)
                    )
                n >>= 1
                if n:
                    power = _compose_pair(power, power, full_order=full_order)
            assert result is not None
            return result
        result = initial
        for _ in range(1, n):
            result = _compose_pair(base, result, full_order=full_order)
        return result

    def inverse(self) -> TpsaMap[TpsaSeriesT]:
        """Return the formal inverse map about a zero-constant expansion point.

        Descriptor parameters are retained as identity substitutions.
        The linear map must be invertible.
        """
        if np.any(self.const_part != 0):
            err_mess = 'Map inversion requires zero constant terms; recenter it first'
            raise ValueError(err_mess)
        jac = self.evaluate_jacobian()
        if np.linalg.matrix_rank(jac) < self.num_vars:
            err_mess = 'Cannot invert map: the linear Jacobian is singular'
            raise ValueError(err_mess)
        if self.is_complex:
            result = [
                self.descriptor.complex_zero(order=self.descriptor.order)
                for _ in range(self.num_vars)
            ]
            target_params = [ComplexTpsa.from_tpsa(t) for t in self.descriptor.params()]
            protected_func = lib.madng_ctpsa_protected_map_inverse_call
            func = lib.mad_ctpsa_minv
        else:
            result = [
                self.descriptor.zero(order=self.descriptor.order) for _ in range(self.num_vars)
            ]
            target_params = list(self.descriptor.params())
            protected_func = lib.madng_tpsa_protected_map_inverse_call
            func = lib.mad_tpsa_minv
        output = (*result, *target_params)
        status = protected_func(
            func,
            self.num_vars + self.num_params,
            self.pointer_array_with_params,
            self.num_vars,
            ffi.new('void*[]', [t.ptr for t in output]),
        )
        if status:
            self.flat[0]._raise_mad_error()
        return cast('TpsaMap[TpsaSeriesT]', self._new_like(result))

    def partial_inverse(self, select: Sequence[SelectionValue]) -> TpsaMap[TpsaSeriesT]:
        """Invert selected variables, leaving other variables and parameters intact.

        ``select`` contains one boolean or zero/one integer per variable.
        """
        if np.any(self.const_part != 0):
            err_mess = 'Partial inversion requires zero constant terms; recenter it first'
            raise ValueError(err_mess)
        if len(select) != self.num_vars:
            err_mess = f'Expected {self.num_vars} selection entries, got {len(select)}'
            raise ValueError(err_mess)
        choices: list[int] = []
        for value in select:
            if isinstance(value, (bool, np.bool_)):
                choices.append(int(value))
            elif isinstance(value, Integral):
                if int(value) not in (0, 1):
                    err_mess = 'Selection entries must be 0 or 1'
                    raise ValueError(err_mess)
                choices.append(int(value))
            else:
                err_mess = 'Selection entries must be booleans or integers'
                raise TypeError(err_mess)
        choices.extend([0] * self.num_params)
        selected = np.flatnonzero(choices[: self.num_vars])
        if len(selected):
            jac = self.evaluate_jacobian()
            block = jac[np.ix_(selected, selected)]
            if np.linalg.matrix_rank(block) < len(selected):
                err_mess = 'Cannot partially invert map: selected Jacobian block is singular'
                raise ValueError(err_mess)

        if self.is_complex:
            result = [
                self.descriptor.complex_zero(order=self.descriptor.order)
                for _ in range(self.num_vars)
            ]
            target_params = [ComplexTpsa.from_tpsa(t) for t in self.descriptor.params()]
            protected_func = lib.madng_ctpsa_protected_map_partial_inverse_call
            func = lib.mad_ctpsa_pminv
        else:
            result = [
                self.descriptor.zero(order=self.descriptor.order) for _ in range(self.num_vars)
            ]
            target_params = list(self.descriptor.params())
            protected_func = lib.madng_tpsa_protected_map_partial_inverse_call
            func = lib.mad_tpsa_pminv
        output = (*result, *target_params)
        status = protected_func(
            func,
            self.num_vars + self.num_params,
            self.pointer_array_with_params,
            self.num_vars,
            ffi.new('void*[]', [t.ptr for t in output]),
            ffi.new('int[]', choices),
        )
        if status:
            self.flat[0]._raise_mad_error()
        return cast('TpsaMap[TpsaSeriesT]', self._new_like(result))

    def exp_poisson(
        self,
        generator: Tpsa | ComplexTpsa,
        *,
        pair_factors: Sequence[float | complex] | None = None,
    ) -> TpsaMap[Tpsa] | TpsaMap[ComplexTpsa]:
        """Apply the Lie exponential generated by f, with the selected Poisson tensor.

        ``pair_factors`` is forwarded to ``TpsaVectorField.from_generator``.
        The default is the native canonical bracket.
        """
        if not isinstance(generator, (Tpsa, ComplexTpsa)):
            err_mess = 'Generator must be a scalar TPSA'
            raise TypeError(err_mess)
        left, right, complex_needed = _align_descriptors(
            generator, self, extend_left=False, extend_right=True
        )
        # MAD-NG's exppb works on *fields* and implements the exponentiated grad
        # Starting from a generator, transforming to a field, and then taking
        # the exponentiated grad amounts to the exponentiated Poisson bracket
        # of the original generator
        left = TpsaVectorField.from_generator(left, pair_factors=pair_factors)
        if left.is_complex and not complex_needed:
            right = right.to_complex()
            complex_needed = True
        return self._exppb(left, right, complex_needed=complex_needed)

    def exp_fgrad(
        self, field: TpsaVectorField[Tpsa] | TpsaVectorField[ComplexTpsa]
    ) -> TpsaMap[Tpsa] | TpsaMap[ComplexTpsa]:
        """Apply the Lie grad exponential to this map: M.exp_fgrad(F) = exp(F^i ∂_i) M."""
        if not isinstance(field, TpsaVectorField):
            err_mess = 'Field must be a vector field'
            raise TypeError(err_mess)
        left, right, complex_needed = _align_descriptors(
            field, self, extend_left=True, extend_right=True
        )
        return self._exppb(left, right, complex_needed=complex_needed)

    @staticmethod
    def _exppb(
        left: TpsaVectorField[Tpsa] | TpsaVectorField[ComplexTpsa],
        right: TpsaMap[Tpsa] | TpsaMap[ComplexTpsa],
        *,
        complex_needed: bool,
    ) -> TpsaMap[Tpsa] | TpsaMap[ComplexTpsa]:
        if complex_needed:
            result = [
                left.descriptor.complex_zero(order=left.descriptor.order)
                for _ in range(left.num_vars)
            ]
            protected_call = lib.madng_ctpsa_protected_map_binary_call
            func = lib.mad_ctpsa_exppb
        else:
            result = [
                left.descriptor.zero(order=left.descriptor.order) for _ in range(left.num_vars)
            ]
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

    def log_fgrad(
        self,
        initial_guess: TpsaVectorField[Tpsa] | TpsaVectorField[ComplexTpsa] | None = None,
        *,
        validate: bool = True,
        atol: float = 1e-12,
        rtol: float = 1e-10,
    ) -> TpsaVectorField[Tpsa] | TpsaVectorField[ComplexTpsa]:
        """Compute a native vector-field logarithm of this coordinate map.

        This is implemented such that I.exp_fgrad(F).log_fgrad = F.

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
        if not np.isfinite(atol) or not np.isfinite(rtol) or atol < 0 or rtol < 0:
            err_mess = 'Validation tolerances must be finite and non-negative'
            raise ValueError(err_mess)
        if initial_guess is not None and not isinstance(initial_guess, TpsaVectorField):
            err_mess = f'Map initial_guess must be a TpsaVectorField! Got {type(initial_guess)}'
            raise TypeError(err_mess)
        if initial_guess is None:
            left = self
            right = None
            complex_needed = left.is_complex
        else:
            left, right, complex_needed = _align_descriptors(
                self, initial_guess, extend_left=True, extend_right=True
            )

        if complex_needed:
            result = [
                left.descriptor.complex_zero(order=left.descriptor.order)
                for _ in range(self.num_vars)
            ]
            protected_func = lib.madng_ctpsa_protected_map_pair_call
            func = lib.mad_ctpsa_logpb
        else:
            result = [
                left.descriptor.zero(order=left.descriptor.order) for _ in range(self.num_vars)
            ]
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
            self.flat[0]._raise_mad_error()
        field = TpsaVectorField(result, copy=False)
        if validate:
            # Compare against `left`, not self: a supplied initial guess can
            # trigger descriptor alignment or real-to-complex promotion.
            reconstructed = TpsaMap(left.descriptor).exp_fgrad(field)
            for name, expected_series, actual_series in zip(
                left.component_names, left.flat, reconstructed.flat, strict=True
            ):
                if not expected_series.is_close(actual_series, atol=atol, rtol=rtol):
                    raise ValueError(
                        'Native log_fgrad did not reconstruct the input map: '
                        f'coordinate {name}. The logarithm may not have converged '
                        'or the map may lie outside the represented TPSA order.'
                    )
        return field

    def log_poisson(
        self,
        initial_guess: TpsaVectorField[Tpsa] | TpsaVectorField[ComplexTpsa] | None = None,
        *,
        validate: bool = True,
        atol: float = 1e-12,
        rtol: float = 1e-10,
        pair_factors: Sequence[float | complex] | None = None,
        extend_order: bool = False,
    ) -> Tpsa | ComplexTpsa:
        """Return the scalar logarithmic generator using MAD-NG's sign.

        Use the same ``pair_factors`` as in ``exp_poisson`` to recover f
        (up to a phase-space-independent integration constant).
        Set ``extend_order=True`` to allow the extra Hamiltonian order.

        When ``validate=True``, reject non-Hamiltonian logarithmic fields or
        generators not reconstructable at the requested order.
        """
        field = self.log_fgrad(initial_guess, validate=validate, atol=atol, rtol=rtol)
        return field.to_generator(
            validate=validate,
            atol=atol,
            rtol=rtol,
            pair_factors=pair_factors,
            extend_order=extend_order,
        )

    def to_complex(self) -> TpsaMap[ComplexTpsa]:
        """Promote the components, preserving the TpsaMap container. Only for typing."""
        return cast('TpsaMap[ComplexTpsa]', super().to_complex())

    # ====================
    # === Typing Casts ===
    # ====================

    def substitute(
        self,
        var_subs: SubstitutionGroup | None = None,
        param_subs: SubstitutionGroup | None = None,
        /,
        *,
        full_order: bool = False,
        **substitutions: Scalar | TpsaSeries,
    ) -> TpsaMap[Tpsa] | TpsaMap[ComplexTpsa]:
        """Substitute variables and parameters, preserving the map type."""
        return cast(
            'TpsaMap[Tpsa] | TpsaMap[ComplexTpsa]',
            super().substitute(var_subs, param_subs, full_order=full_order, **substitutions),
        )
