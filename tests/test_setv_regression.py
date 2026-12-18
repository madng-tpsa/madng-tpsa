"""Regression tests for the MAD-NG setv active-order bookkeeping."""

import numpy as np
import pytest

from madng_tpsa import ComplexTpsa, Descriptor, Tpsa


@pytest.mark.parametrize('scalar_cls', [Tpsa, ComplexTpsa])
@pytest.mark.parametrize('method', ['auto', 'block'])
@pytest.mark.parametrize(
    'active, block',
    [
        ([], [10, 11]),  # activate order 3 on an empty series
        ([1], [10, 11]),  # extend upwards across an inactive order
        ([10], [2, 3]),  # extend downwards across an inactive order
        ([], [2, 3]),  # partial first order on an empty series
        ([10], [0]),  # constant-only block must not activate any order
        ([10], [4, 5]),  # partial lower order; clear its untouched suffix
        ([1, 10], [4, 5]),  # preserve the already active orders
        ([1, 2, 3], [2, 3]),  # preserve an unselected active coefficient
        ([10], [0, 1]),  # constant and part of an inactive first order
        ([1, 2, 3], [1, 2, 3]),  # overwrite a complete active order
    ],
)
def test_setv_does_not_expose_inactive_coefficients(scalar_cls, method, active, block):
    d = Descriptor(var_names=('q', 'p', 'y'), order=4)
    t = scalar_cls(d)
    ptr = t.ptr
    # 3 variables, total order 4: 35 coefficients, with order 3 starting at 10.
    indices = np.arange(35)
    poison = 100.0 + indices
    if scalar_cls is ComplexTpsa:
        poison = poison + 1j * (200.0 + indices)
    # Poison the SAME native allocation deterministically using individual
    # setters. clear() resets the active order range, not the backing memory.
    t.set_coefficients_by_index(indices, poison, method='scalar')
    t.clear()
    expected = np.zeros_like(poison)
    np.testing.assert_array_equal(t.get_coefficients_by_index(indices, method='scalar'), expected)
    if active:
        expected[active] = poison[active]
        t.set_coefficients_by_index(active, expected[active], method='scalar')
    # Include zeros in block writes: they must overwrite existing coefficients
    # and must not expose stale values in previously inactive orders.
    values = np.arange(len(block), dtype=float) + 1.0
    if scalar_cls is ComplexTpsa:
        values = values + 2j
    if len(block) > 1:
        values[-1] = 0
    expected[block] = values
    t.set_coefficients_by_index(block, values, method=method)
    assert t.ptr == ptr
    np.testing.assert_array_equal(t.get_coefficients_by_index(indices, method='scalar'), expected)
    np.testing.assert_array_equal(t.get_coefficients_by_index(indices, method='block'), expected)
