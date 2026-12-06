"""Coordinate changes and independent memory ownership."""

from __future__ import annotations

import numpy as np
import pytest

from madng_tpsa import ComplexTpsa, Descriptor, Tpsa, TpsaMap, TpsaTensor


def test_momentum_parameter_change_basis() -> None:
    d = Descriptor(('x',), order=5, param_names=('pzeta', 'k'), param_order=4, max_orders=(5, 4, 2))
    pzeta = d.param('pzeta')  # Deliberately only first-order allocated.
    b0 = 0.6
    result = pzeta.change_basis(
        {
            'pzeta': lambda delta: (
                (2 * delta + delta**2) / (1 + np.sqrt(1 + b0**2 * (2 * delta + delta**2)))
            ),
        },
        full_order=True,
    )
    new = result.descriptor
    assert new.var_names == ('x',)
    assert new.param_names == ('delta', 'k')
    assert new.max_orders == d.max_orders
    assert new.param_order == d.param_order
    assert new.order == d.order
    assert result.truncation_order == d.order
    assert result[0, 1, 0] == pytest.approx(1.0)
    assert result[0, 2, 0] == pytest.approx((1 - b0**2) / 2)
    assert result[0, 3, 0] == pytest.approx(-(b0**2) * (1 - b0**2) / 2)
    assert pzeta.descriptor is d
    assert pzeta.truncation_order == 1
    assert pzeta.monomial_coeffs() == {(0, 1, 0): 1.0}
    assert result.ptr != pzeta.ptr
    result.const_part = 5.0
    assert pzeta.const_part == 0.0


def test_multidimensional_simultaneous_change() -> None:
    d = Descriptor(('x', 'y'), order=4, param_names=('k',), param_order=2)
    x, y = d.vars()
    k = d.param('k')
    t = x**2 + 3 * x * y + y + k
    result = t.change_basis(
        {'x': lambda u, v: u + v**2, 'y': lambda u, v: u - v},
        names={'x': 'u', 'y': 'v'},
    )
    new = result.descriptor
    assert new.var_names == ('u', 'v')
    assert new.param_names == ('k',)
    u, v = new.vars()
    kk = new.param('k')
    expected = (u + v**2) ** 2 + 3 * (u + v**2) * (u - v) + u - v + kk
    assert not (result - expected).monomial_coeffs(tol=1e-12)
    assert t.descriptor is d


def test_inference_with_unchanged_coordinate_and_defaults() -> None:
    d = Descriptor(('x', 'y'), order=4)
    x, y = d.vars()
    result = (x + y).change_basis({'x': lambda u, y, scale=2: scale * u + y})
    u, yy = result.descriptor.vars()
    assert result.descriptor.var_names == ('u', 'y')
    assert not (result - 2 * u - 2 * yy).monomial_coeffs(tol=1e-12)


def test_swap_names_and_simultaneous_substitution() -> None:
    d = Descriptor(('x', 'y'), order=3)
    x, y = d.vars()
    result = (x + 2 * y).change_basis({'x': lambda y: y, 'y': lambda x: x})
    assert result.descriptor.var_names == ('y', 'x')
    yy, xx = result.descriptor.vars()
    assert not (result - yy - 2 * xx).monomial_coeffs(tol=1e-12)


def test_mixed_variable_parameter_and_complex_promotion() -> None:
    d = Descriptor(('x',), order=4, param_names=('k',), param_order=3, max_orders=(4, 3))
    x = d.var('x')
    k = d.param('k')
    t = TpsaTensor([x, k])
    result = t.change_basis(
        {'x': lambda u, v: u + 1j * v, 'k': lambda u, v: v + u**2},
        names={'x': 'u', 'k': 'v'},
        full_order=True,
    )
    assert result.descriptor.var_names == ('u',)
    assert result.descriptor.param_names == ('v',)
    assert result.descriptor.max_orders == (4, 3)
    assert result.is_complex
    assert not t.is_complex
    assert all(isinstance(component, ComplexTpsa) for component in result.flat)
    u = result.descriptor.var('u')
    v = result.descriptor.param('v')
    assert not (result.flat[0] - u - 1j * v).monomial_coeffs(tol=1e-12)
    assert not (result.flat[1] - v - u**2).monomial_coeffs(tol=1e-12)


def test_complex_scalar_and_constant_transformation() -> None:
    d = Descriptor(('x',), order=3)
    t = 1j * d.var('x')
    result = t.change_basis({'x': lambda u: u**2})
    u = result.descriptor.var('u')
    assert isinstance(result, ComplexTpsa)
    assert not (result - 1j * u**2).monomial_coeffs(tol=1e-12)
    constant = t.change_basis({'x': lambda: 2}, names={'x': 'u'})
    assert constant.monomial_coeffs() == {(0,): 2j}


@pytest.mark.parametrize('kind', ['empty', 'identity', 'nonlinear'])
def test_tensor_view_and_repeated_slots_own_memory(kind: str) -> None:
    d = Descriptor(('x', 'y'), order=4)
    x, y = d.vars()
    parent = TpsaTensor([[x, y, x], [y, x, y]])
    view = parent[:, ::-1].transpose()
    transformations = {
        'empty': {},
        'identity': {'x': lambda x: x},
        'nonlinear': {'x': lambda u: u + u**2},
    }[kind]
    result = view.change_basis(transformations)
    assert result.shape == (3, 2)
    for i, component in enumerate(result.flat):
        assert all(component.ptr != old.ptr for old in parent.flat)
        assert all(component.ptr != other.ptr for other in result.flat[:i])
    assert [component.monomial_coeffs() for component in parent.flat] == [
        {(1, 0): 1.0},
        {(0, 1): 1.0},
        {(1, 0): 1.0},
        {(0, 1): 1.0},
        {(1, 0): 1.0},
        {(0, 1): 1.0},
    ]
    u, v = result.descriptor.vars()
    a = u + u**2 if kind == 'nonlinear' else u
    expected = [a, v, v, a, a, v]
    for actual, wanted in zip(result.flat, expected, strict=True):
        assert not (actual - wanted).monomial_coeffs(tol=1e-12)
    result.flat[0].const_part = 42.0
    assert x.const_part == 0.0
    assert result.flat[3].const_part == 0.0
    x.const_part = 7.0
    assert result.flat[4].const_part == 0.0


def test_callback_coordinates_do_not_alias_other_callbacks() -> None:
    d = Descriptor(('x', 'y'), order=3)
    x, y = d.vars()

    def shifted(u: Tpsa) -> Tpsa:
        u.const_part = 2.0
        return u

    result = TpsaTensor([x, y]).change_basis(
        {'x': shifted, 'y': lambda u, v: u + v}, names={'x': 'u', 'y': 'v'}
    )
    assert result.flat[0].const_part == 2.0
    assert result.flat[1].const_part == 0.0
    assert x.const_part == y.const_part == 0.0


def test_map_type_and_input_substitution() -> None:
    d = Descriptor(('x', 'y'), order=3)
    x, y = d.vars()
    m = TpsaMap([x + y, y])
    result = m.change_basis({'x': lambda u: u**2})
    assert isinstance(result, TpsaMap)
    assert result.descriptor.var_names == ('u', 'y')
    u, yy = result.descriptor.vars()
    assert not (result.flat[0] - u**2 - yy).monomial_coeffs(tol=1e-12)
    assert not (result.flat[1] - yy).monomial_coeffs(tol=1e-12)


def test_invalid_transformations() -> None:
    d = Descriptor(('x', 'y'), order=3)
    x, y = d.vars()
    with pytest.raises(KeyError, match='Unknown source'):
        x.change_basis({'z': lambda u: u})
    with pytest.raises(ValueError, match='Cannot infer'):
        x.change_basis({'x': lambda u, v: u + v})
    with pytest.raises(ValueError, match='unique'):
        x.change_basis({'x': lambda y: y}, names={'x': 'y'})
    with pytest.raises(ValueError, match='Unknown arguments'):
        x.change_basis({'x': lambda u, v: u + v}, names={'x': 'u'})
    with pytest.raises(ValueError, match='untransformed'):
        x.change_basis({}, names={'y': 'v'})
    with pytest.raises(ValueError, match='new descriptor'):
        x.change_basis({'x': lambda _u: y})
    with pytest.raises(TypeError, match='Variadic'):
        x.change_basis({'x': lambda *u: u[0]})
