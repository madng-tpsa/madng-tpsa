"""Pointer stability, explicit sharing, and bulk coefficient regressions."""

import numpy as np
import pytest

from madng_tpsa import ComplexTpsa, Descriptor, TpsaMap, TpsaTensor


@pytest.mark.parametrize('complex_', [False, True])
def test_scalar_inplace_and_copy_from(complex_):
    d = Descriptor(var_names=('x', 'p'), order=4)
    x, y = d.vars()
    a = x + 2
    if complex_:
        a = ComplexTpsa.from_tpsa(a)
    alias, ptr = a, a.ptr
    a += 2
    a -= y
    a *= 2
    a /= 2
    a **= 2
    assert a is alias and a.ptr == ptr
    np.testing.assert_allclose(a.evaluate([1.0, 0.0]), 25.0)
    a.copy_from(5)
    assert a.is_constant() and a.const_part == 5
    assert a.ptr == ptr
    other = Descriptor(var_names=('p', 'x'), order=3)
    a.copy_from(other.var('x') + 2 * other.var('p'))
    np.testing.assert_allclose(a.evaluate([3.0, 4.0]), 11.0)
    assert a.ptr == ptr


def test_lossy_mutations_rejected():
    d = Descriptor(var_names=('x', 'p'), order=4)
    x = d.var('x')
    a = d.var('x', order=1)
    ptr = a.ptr
    with pytest.raises(ValueError):
        a.copy_from(x**2)
    with pytest.raises(ValueError):
        a += x**2
    with pytest.raises(ValueError):
        a *= x
    assert a == d.var('x') and a.ptr == ptr
    a.copy_from(x**2, truncate=True)
    assert a.is_zero() and a.ptr == ptr


def test_named_mutation_and_selection():
    d = Descriptor(var_names=('x', 'p'), order=4)
    x, y = d.vars()
    m = TpsaMap([x, y])
    original = m.x
    pointer_array = m.pointer_array
    m.x += 5
    assert m.x is m['x'] is original and x.const_part == 0
    m['x'] = 7
    assert original.is_constant() and original.const_part == 7
    assert m.pointer_array is pointer_array
    independent = m[['x', 'x']]
    assert isinstance(independent, TpsaTensor)
    independent.const_part = [1, 2]
    assert m.x.const_part == 7
    shared = m.select(['x', 'p'])
    shared.const_part = [3, 4]
    assert m.x.const_part == 3
    m[['x', 'p']] = m.select(['p', 'x'])
    np.testing.assert_array_equal(m.const_part, [4, 3])
    assert m.x is original
    with pytest.raises(KeyError):
        _ = m['unknown']
    shared = TpsaTensor([x, x], copy=False)
    shared.const_part = [8, 9]
    assert x.const_part == 9 and shared[0] is shared[1]


@pytest.mark.parametrize('complex_', [False, True])
@pytest.mark.parametrize('method', ['auto', 'scalar', 'block'])
def test_bulk_coefficients(complex_, method):
    d = Descriptor(var_names=('x', 'p'), param_names=('k',), order=4)
    a = d.complex_zero() if complex_ else d.zero()
    x, y = d.vars()
    m = TpsaTensor([a, a])
    ptrs = [tt.ptr for tt in m.flat]
    values = np.array([[1.0, 2.0], [3.0, 4.0]])
    if complex_:
        values = values + 1j
    m.set_coefficients_by_index([1, 2], values, method=method)
    np.testing.assert_array_equal(m.get_coefficients_by_index([1, 2], method=method), values)
    np.testing.assert_array_equal(m.linear_coefficients, values)
    m.linear_param_coefficients = [[5], [6]]
    np.testing.assert_array_equal(m.linear_param_coefficients, [[5], [6]])
    m.set_coefficients([(2, 0, 0), (0, 0, 0)], [[7, 8], [9, 10]])
    np.testing.assert_array_equal(m.get_coefficients([(2, 0, 0), (0, 0, 0)]), [[7, 8], [9, 10]])
    np.testing.assert_array_equal(m.linear_coefficients, values)
    assert [tt.ptr for tt in m.flat] == ptrs
    assert a.is_zero()


def test_colliding_component_name():
    d = Descriptor(var_names=('copy', 'shape'), order=2)
    m = TpsaMap(d)
    m['copy'] = 3
    assert callable(m.copy) and m['copy'].const_part == 3
