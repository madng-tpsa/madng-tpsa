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
    hamiltonian_flow,
    lie_exp,
    lie_log_field,
    lie_log_generator,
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
    with pytest.warns(UserWarning, match='mismatched truncation orders'):
        result = compose(outer, inner, full_order=False)
    assert result.truncation_orders.tolist() == [2, 3, 0]
    assert result.is_complex == complex_input
    expected = TpsaTensor([x**2, (y + 1) ** 3, d.zero(order=0)])
    if complex_input:
        expected = expected.to_complex()
    assert result.is_close(expected)
    with pytest.warns(UserWarning, match='mismatched truncation orders'):
        full = compose(outer, inner)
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
    flow = lie_exp(f)
    reverse = lie_exp(-f)
    m = TpsaMap([q + p, p])
    assert isinstance(flow, TpsaMap)
    assert compose(flow, reverse).is_close(TpsaMap(d))
    assert compose(m, flow).is_close(lie_exp(f, m))
    assert (reverse**m**flow).is_close(compose(reverse, m, flow))


def test_centred_uniform_order_associativity():
    d = Descriptor(('q', 'p'), order=4)
    q, p = d.vars()
    a = TpsaMap([q + p**2, p])
    b = TpsaMap([q, p + q**2])
    c = TpsaMap([q + p, p])
    assert compose(a, b, c).is_close(compose(compose(a, b), c))


def test_composition_requires_two_operands_and_power_one_copies():
    d = Descriptor(('x',), order=5)
    x = d.var('x')
    m = TpsaMap([x.truncate(2)])
    with pytest.raises(TypeError):
        compose(m)  # type: ignore
    one = m.composition_power(1)
    assert one.truncation_order == 2
    assert one[0].ptr != m[0].ptr
    assert m.composition_power(2).truncation_order == 5
    assert m.composition_power(2, full_order=False).truncation_order == 2


@pytest.mark.parametrize('full_order', (False, True))
def test_order_mismatch_warns_once_for_chain(*, full_order):
    d = Descriptor(('x',), order=5)
    x = d.var('x')
    a = TpsaMap([(x**2).truncate(2)])
    b = TpsaMap([(x + x**2).truncate(3)])
    c = TpsaMap([x])
    with pytest.warns(UserWarning, match='mismatched truncation orders') as record:
        result = compose(a, b, c, full_order=full_order)
    assert len(record) == 1
    assert result.truncation_order == (5 if full_order else 2)
    expected = (x + x**2) ** 2 if full_order else x**2
    assert result[0].is_close(expected)


def test_descriptor_order_mismatch_with_equal_active_orders():
    d1 = Descriptor(('x',), order=3)
    d2 = Descriptor(('x',), order=5)
    a = TpsaMap([d1.var('x', order=2)])
    b = TpsaMap([d2.var('x', order=2)])
    with pytest.warns(UserWarning, match='descriptor orders'):
        result = compose(a, b)
    assert result.descriptor is d2
    assert result.truncation_order == 5


def test_map_subclass_composition_hook():
    class TrackingMap(TpsaMap):
        def _composition_operand(self):
            return TpsaMap(self.components, copy=False)

    d = Descriptor(('q', 'p'), order=3)
    m = TrackingMap(d)
    assert type(compose(m, TpsaMap(d))) is TpsaMap
    assert type(compose(TpsaMap(d), m)) is TpsaMap
    assert type(m.composition_power(2)) is TpsaMap
    q, p = d.vars()
    assert type(lie_exp(q**2 / 2, m)) is TpsaMap
    assert type(lie_exp(TpsaVectorField([p, d.zero()]), m)) is TpsaMap
    assert type(hamiltonian_flow(q**2 / 2, 1, m)) is TpsaMap
    assert type(lie_log_field(m)) is TpsaVectorField


def test_lie_exp_and_hamiltonian_flow_sign_and_optional_map():
    d = Descriptor(('q', 'p'), order=4)
    q, p = d.vars()
    f = p**2 / 2
    m = TpsaMap([q + p, p + q])
    field = TpsaVectorField.from_generator(f)
    assert lie_exp(f).is_close(TpsaMap([q - p, p]))
    assert lie_exp(field).is_close(lie_exp(f))
    assert lie_exp(f, m).is_close(lie_exp(field, m))
    assert lie_exp(f, m).is_close(TpsaMap([q, q]))
    assert lie_exp(f, m).is_close(compose(m, lie_exp(f)))
    assert hamiltonian_flow(f, 2).is_close(TpsaMap([q + 2 * p, p]))
    assert hamiltonian_flow(f, -2).is_close(TpsaMap([q - 2 * p, p]))
    assert hamiltonian_flow(f, 0, m).is_close(m)
    assert hamiltonian_flow(f, 2, m).is_close(lie_exp(-2 * f, m))
    assert hamiltonian_flow(f, 2, pair_factors=(3,)).is_close(TpsaMap([q + 6 * p, p]))
    assert lie_exp(ComplexTpsa.from_tpsa(f)).is_complex
    assert lie_exp(field.to_complex(), m).is_complex
    with pytest.raises(TypeError, match='pair_factors'):
        lie_exp(field, pair_factors=(1,))
    with pytest.raises(TypeError, match='generator'):
        lie_exp(m)  # type: ignore
    with pytest.raises(TypeError, match='map must'):
        lie_exp(f, field)  # type: ignore
    with pytest.raises(TypeError, match='Hamiltonian'):
        hamiltonian_flow(field)  # type: ignore
    with pytest.raises(ValueError, match='finite'):
        hamiltonian_flow(f, np.inf)


def test_lie_logarithms_are_external_and_recover_infinitesimal_generators():
    d = Descriptor(('q', 'p'), order=5)
    q, _ = d.vars()
    f = q**3 / 30
    field = TpsaVectorField.from_generator(f)
    mapping = lie_exp(f)
    assert lie_log_generator(mapping).is_close(f)
    assert lie_log_field(mapping).is_close(field)
    assert lie_exp(lie_log_generator(mapping)).is_close(mapping)
    assert lie_exp(lie_log_field(mapping)).is_close(mapping)
    for name in ('exp_poisson', 'exp_fgrad', 'log_poisson', 'log_fgrad'):
        assert not hasattr(mapping, name)
    for bad in (q, field, None):
        with pytest.raises(TypeError, match='TpsaMap'):
            lie_log_field(cast('Any', bad))
        with pytest.raises(TypeError, match='TpsaMap'):
            lie_log_generator(cast('Any', bad))


def test_full_order_preserves_generated_intermediate_terms():
    d = Descriptor(('x',), order=5)
    x = d.var('x')
    a = TpsaMap([x.truncate(2)])
    b = TpsaMap([(x**2).truncate(2)])
    c = TpsaMap([(x**2).truncate(2)])
    # All three input orders agree. No mismatch warning should be issued
    # merely because an intermediate was computed at full descriptor order.
    result = compose(a, b, c)
    assert result.truncation_order == 5
    assert result[0].is_close(x**4)
    reduced = compose(a, b, c, full_order=False)
    assert reduced.truncation_order == 2
    assert reduced[0].is_zero()
