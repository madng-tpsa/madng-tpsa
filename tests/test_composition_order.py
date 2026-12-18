"""Active-order propagation in composition and coordinate changes."""

from __future__ import annotations

import numpy as np
import pytest

from madng_tpsa import (
    ComplexTpsa,
    Descriptor,
    TpsaMap,
    TpsaTensor,
    TpsaVector,
    TpsaVectorField,
    compose,
)


@pytest.mark.parametrize('operation', ['compose', 'substitute', 'change_basis'])
@pytest.mark.parametrize('full_order', [False, True])
@pytest.mark.parametrize('complex_input', [False, True])
def test_component_orders_and_ownership(
    operation: str, *, full_order: bool, complex_input: bool
) -> None:
    d = Descriptor(('x',), order=5)
    x = d.var('x')
    f_real = (x**2).truncate(2)
    g_real = (x**2).truncate(3)
    f = ComplexTpsa.from_tpsa(f_real) if complex_input else f_real
    g = ComplexTpsa.from_tpsa(g_real) if complex_input else g_real
    parent = TpsaTensor([[f, g], [f, g]])
    view = parent[:, ::-1].transpose()
    inner = x + x**2
    if operation == 'compose':
        with pytest.warns(UserWarning, match='mismatched truncation orders'):
            result = compose(view, TpsaMap([inner]), full_order=full_order)
    elif operation == 'substitute':
        result = view.substitute(x=inner, full_order=full_order)
    else:
        result = view.change_basis({'x': lambda u: u + u**2}, full_order=full_order)

    assert result.shape == view.shape
    assert result.is_complex == complex_input
    for i, (src, dst) in enumerate(zip(view.flat, result.flat, strict=True)):
        order = 5 if full_order else src.truncation_order
        assert dst.truncation_order == order
        expected = {(2,): 1.0}
        if order >= 3:
            expected[(3,)] = 2.0
        if order >= 4:
            expected[(4,)] = 1.0
        assert dst.monomial_coeffs() == expected
        assert all(dst.ptr != old.ptr for old in parent.flat)
        assert all(dst.ptr != other.ptr for other in result.flat[:i])
    result.flat[0].const_part = 12.0
    assert g.const_part == 0.0
    assert result.flat[1].const_part == 0.0


@pytest.mark.parametrize('full_order', [False, True])
def test_momentum_basis_order(*, full_order: bool) -> None:
    d = Descriptor(('x',), order=6, param_names=('pzeta',), param_order=6)
    p = d.param('pzeta')
    # Build an input with order 5 and a nonzero fifth-order term.
    q = d.constant(62.0)
    q[0, 5] = 3.0
    q = q.truncate(5)
    b0 = 0.6

    def pzeta_from_delta(delta):
        u = 2 * delta + delta**2
        return u / (1 + np.sqrt(1 + b0**2 * u))

    result = q.change_basis({'pzeta': pzeta_from_delta}, full_order=full_order)
    assert result.descriptor.param_names == ('delta',)
    assert result.truncation_order == (6 if full_order else 5)
    assert result[0, 5] == pytest.approx(3.0)
    if full_order:
        assert result[0, 6] == pytest.approx(15 * (1 - b0**2) / 2)
    else:
        assert (0, 6) not in result.monomial_coeffs(tol=0.0)
    assert p.truncation_order == 1
    assert q.truncation_order == 5


def test_implicit_parameter_identity_and_descriptor_union() -> None:
    d = Descriptor(('x',), order=4, param_names=('k',), param_order=3)
    bigger = Descriptor(('x',), order=6, param_names=('k', 'j'), param_order=4)
    f = (d.var('x') ** 2).truncate(2)
    x = bigger.var('x')
    inner = TpsaMap([x + x**2])
    with pytest.warns(UserWarning, match='mismatched truncation orders'):
        result = compose(f, inner, full_order=False)
    assert result.descriptor is bigger
    assert result.truncation_order == 2
    assert result.monomial_coeffs() == {(2, 0, 0): 1.0}
    with pytest.warns(UserWarning, match='mismatched truncation orders'):
        full = compose(f, inner)
    assert full.truncation_order == 6
    assert full.monomial_coeffs() == {(2, 0, 0): 1.0, (3, 0, 0): 2.0, (4, 0, 0): 1.0}
    # A first-order implicit identity must not cap the outer polynomial.
    q = bigger.constant(0.0)
    q[0, 3, 0] = 2.0
    assert compose(q, inner).monomial_coeffs() == {(0, 3, 0): 2.0}


def test_operators_and_subclasses() -> None:
    d = Descriptor(('x', 'y'), order=4)
    x, y = d.vars()
    f = (x**2).truncate(2)
    m = TpsaMap([x + x**2, y])
    outer = TpsaMap([f, y])
    field = TpsaVectorField([f, y])
    with pytest.warns(UserWarning, match='mismatched truncation orders'):
        assert (f**m).truncation_order == 4
    with pytest.warns(UserWarning, match='mismatched truncation orders'):
        operator_result = outer**m
    with pytest.warns(UserWarning, match='mismatched truncation orders'):
        default = compose(outer, m)
    assert operator_result.is_close(default)
    assert default.flat[0].truncation_order == 4
    with pytest.warns(UserWarning, match='mismatched truncation orders'):
        reduced = compose(outer, m, full_order=False)
    for result in (reduced, outer.substitute(x=x + x**2)):
        assert isinstance(result, TpsaMap)
        assert result.flat[0].truncation_order == 2
    with pytest.raises(TypeError, match='vector field'):
        compose(field, m)
    assert isinstance(field.substitute(x=x + x**2), TpsaVectorField)
    assert field.substitute(x=x + x**2, full_order=True).flat[0].truncation_order == 4
    vector = TpsaVector([f, y])
    assert vector.substitute(x=x + x**2).flat[0].truncation_order == 2
    assert vector.substitute(x=x + x**2, full_order=True).flat[0].truncation_order == 4


@pytest.mark.parametrize('full_order', [False, True])
def test_empty_and_reserved_coordinate(*, full_order: bool) -> None:
    d = Descriptor(('full_order',), order=4)
    x = d.var('full_order')
    f = x.truncate(1)
    t = TpsaTensor([f, f])
    order = 4 if full_order else 1
    for result in (
        t.substitute(full_order=full_order),
        t.change_basis({}, full_order=full_order),
        t.substitute([x + x**2], full_order=full_order),
        t.change_basis(
            {'full_order': lambda full_order: full_order + full_order**2},
            full_order=full_order,
        ),
    ):
        assert all(v.truncation_order == order for v in result.flat)
        assert all(v.ptr != f.ptr for v in result.flat)
        assert result.flat[0].ptr != result.flat[1].ptr


def test_low_order_inner_identity_does_not_cap_outer() -> None:
    d = Descriptor(('x',), order=5)
    x = d.var('x')
    f = (x**4).truncate(4)
    inner = TpsaMap([x.truncate(1)])
    with pytest.warns(UserWarning, match='mismatched truncation orders'):
        result = compose(f, inner)
    assert result.truncation_order == 5
    assert result.monomial_coeffs() == {(4,): 1.0}
    with pytest.warns(UserWarning, match='mismatched truncation orders'):
        assert compose(f, inner, full_order=False).truncation_order == 4


def test_complex_promotion_preserves_source_order() -> None:
    d = Descriptor(('x',), order=4)
    x = d.var('x')
    f = (x**2).truncate(2)
    result = TpsaTensor([f]).substitute(x=x + 1j * x**2)
    assert result.is_complex
    assert result.flat[0].truncation_order == 2
    assert result.flat[0].monomial_coeffs() == {(2,): 1.0}
    full = TpsaTensor([f]).substitute(x=x + 1j * x**2, full_order=True)
    assert full.flat[0].monomial_coeffs() == {(2,): 1.0, (3,): 2j, (4,): -1.0}


def test_first_order_parameter_basis_defaults_to_first_order() -> None:
    d = Descriptor(('x',), order=4, param_names=('k',), param_order=3)
    k = d.param('k')
    result = k.change_basis({'k': lambda u: u + u**2})
    assert result.truncation_order == 1
    assert result.monomial_coeffs() == {(0, 1): 1.0}
    full = k.change_basis({'k': lambda u: u + u**2}, full_order=True)
    assert full.truncation_order == d.order
    assert full.monomial_coeffs() == {(0, 1): 1.0, (0, 2): 1.0}
