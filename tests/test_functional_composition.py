"""Right-associated composition, descriptor embedding and Lie maps."""

from typing import Any, cast

import numpy as np
import pytest

from madng_tpsa import (
    ComplexTpsa,
    Descriptor,
    TpsaMap,
    TpsaTensor,
    TpsaVectorField,
    compose,
    exp_poisson,
)


def test_translated_map_grouping_and_power():
    d = Descriptor(('x',), order=2)
    x = d.var('x')
    m = TpsaMap([1 + x**2])
    right = compose(m, m, m)
    left = compose(compose(m, m), m)
    assert right[0].is_close(5 + 8 * x**2)
    assert left[0].is_close(4 + 4 * x**2)
    assert (m**m**m).is_close(right)
    assert m.composition_power(3).is_close(right)
    assert not left.is_close(right)
    assert m.composition_power(1).is_close(m)
    assert m.composition_power(1)[0].ptr != m[0].ptr
    assert m.to_complex().composition_power(0).is_complex


def test_composition_subset_and_parameter_union():
    small = Descriptor(('x',), order=4, param_names=('k',))
    big = Descriptor(('x', 'y'), order=4, param_names=('h',))
    x = small.var('x')
    k = small.param('k')
    xb, y = big.vars()
    h = big.param('h')
    m = TpsaMap([x + k])
    n = TpsaMap([xb + y + h, y])
    left = compose(m, n)
    right = compose(n, m)
    assert left.descriptor.var_names == ('x', 'y')
    assert left.descriptor.param_names == ('k', 'h')
    assert right.descriptor.param_names == ('h', 'k')
    np.testing.assert_allclose(left.evaluate((2, 3), param_values=(4, 5)), (14, 3))
    np.testing.assert_allclose(right.evaluate((2, 3), param_values=(5, 4)), (14, 3))
    scalar = compose(x, n)
    tensor = compose(TpsaTensor([x]), n)
    assert tensor.shape == (1,)
    assert scalar.descriptor is tensor.descriptor
    assert scalar.is_close(tensor[0])  # type: ignore
    other = Descriptor(('y', 'z'), order=4)
    with pytest.raises(ValueError, match='variable'):
        compose(n, TpsaMap(other))


@pytest.mark.parametrize('complex_input', (False, True))
def test_full_order_and_mixed_outer_allocations(*, complex_input):
    d = Descriptor(('x', 'y'), order=5)
    x, y = d.vars()
    outer = TpsaTensor([(x**2).truncate(2), (y**3).truncate(3), d.zero(order=0)])
    inner = TpsaMap([x + x**2, y + 1])
    if complex_input:
        inner = inner.to_complex()
    result = compose(outer, inner)
    assert result.truncation_orders.tolist() == [2, 3, 0]
    assert result.is_complex == complex_input
    expected = TpsaTensor([x**2, (y + 1) ** 3, d.zero(order=0)])
    if complex_input:
        expected = expected.to_complex()
    assert result.is_close(expected)
    full = compose(outer, inner, full_order=True)
    assert full.truncation_orders.tolist() == [5, 5, 5]
    assert full[0].is_close((x + x**2) ** 2)  # type: ignore


def test_operator_dispatch_and_removed_operators():
    d = Descriptor(('q', 'p'), order=4)
    q, p = d.vars()
    m = TpsaMap([q + p, p])
    f = q + 2
    g = p + 1
    assert (f**2).is_close(f * f)
    assert (f**g).is_close((g * f.log()).exp())
    assert (f**m).is_close(compose(f, m))
    z = ComplexTpsa.from_tpsa(f)
    assert (z**m).is_close(compose(z, m))
    assert isinstance(f ** m.to_complex(), ComplexTpsa)
    saved = f.copy()
    alias = f
    f **= m
    assert alias.is_close(saved)
    assert f.is_close(compose(saved, m))
    for method in ('compose', 'pullback', '__lshift__', '__rshift__', '__xor__'):
        assert not hasattr(m, method)
    for bad in (g, TpsaTensor([q]), 3):
        with pytest.raises(TypeError):
            compose(m, cast('Any', bad))
    field = TpsaVectorField([p, q])
    with pytest.raises(TypeError, match='vector field'):
        compose(field, m)
    with pytest.raises(TypeError, match='vector field'):
        _ = field**m
    assert f.substitute(q=q + p).is_close(compose(f, m))


def test_lie_exponential_is_a_map_and_composes():
    d = Descriptor(('q', 'p'), order=5)
    q, p = d.vars()
    f = q**3 / 3
    flow = exp_poisson(f)
    reverse = exp_poisson(-f)
    m = TpsaMap([q + p, p])
    assert isinstance(flow, TpsaMap)
    assert compose(flow, reverse).is_close(TpsaMap(d))
    assert compose(m, flow).is_close(m.exp_poisson(f))
    assert (reverse**m**flow).is_close(compose(reverse, m, flow))


def test_centred_uniform_order_associativity():
    d = Descriptor(('q', 'p'), order=4)
    q, p = d.vars()
    a = TpsaMap([q + p**2, p])
    b = TpsaMap([q, p + q**2])
    c = TpsaMap([q + p, p])
    assert compose(a, b, c).is_close(compose(compose(a, b), c))
