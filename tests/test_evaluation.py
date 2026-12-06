"""Scalar and batched numerical evaluation regressions."""

from __future__ import annotations

import numpy as np
import pytest

from madng_tpsa import ComplexTpsa, Descriptor, TpsaMap, TpsaTensor


def test_scalar_evaluate() -> None:
    d = Descriptor(('x', 'p'), order=4, param_names=('k',), param_order=2)
    x, p = d.vars()
    k = d.param('k')
    f = 2 + x**2 + p * k
    assert isinstance(f.evaluate([2, 3], [4]), float)
    assert f.evaluate([2, 3], [4]) == 18
    assert f.evaluate([2, 3]) == 6
    assert f.evaluate(param_values=[4]) == 2
    assert f.evaluate() == 2
    np.testing.assert_allclose(f.evaluate([[1, 2], [3, 4]], [5]), [13, 31])
    np.testing.assert_allclose(f.evaluate([2, 3], [[1], [2], [3]]), [9, 12, 15])
    np.testing.assert_allclose(f.evaluate([[1, 2], [3, 4]], [[5], [6]]), [13, 35])
    np.testing.assert_allclose(f.evaluate([[1, 2]]), [3])
    empty = f.evaluate(np.empty((0, 2)))
    assert isinstance(empty, np.ndarray)
    assert empty.shape == (0,)


def test_tensor_evaluate_broadcast_and_view() -> None:
    d = Descriptor(('x', 'p'), order=4, param_names=('k',), param_order=2)
    x, p = d.vars()
    k = d.param('k')
    tensor = TpsaTensor([[x + k, p, x * p], [x**2, p * k, k**2]])
    # Non-contiguous coordinates and an independent grid of parameter values.
    variables = np.arange(12.0).reshape(3, 4)[:, ::2][:, None, :]
    parameters = np.array([1.0, 3.0])[None, :, None]
    xx, pp, kk = np.broadcast_arrays(variables[..., 0], variables[..., 1], parameters[..., 0])
    expected = np.stack((xx + kk, pp, xx * pp, xx**2, pp * kk, kk**2), axis=-1)
    expected = expected.reshape(3, 2, 2, 3)
    actual = tensor.evaluate(variables, parameters)
    assert actual.shape == (3, 2, 2, 3)
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(tensor.T.evaluate(variables, parameters), expected.swapaxes(-1, -2))
    np.testing.assert_allclose(tensor[1].evaluate(variables, parameters), expected[..., 1, :])
    np.testing.assert_allclose(tensor.evaluate([1, 2], [3]), [[4, 2, 2], [1, 6, 9]])
    assert tensor.evaluate(np.empty((0, 2))).shape == (0, 2, 3)


def test_map_evaluate() -> None:
    d = Descriptor(('x', 'p'), order=4)
    x, p = d.vars()
    m = TpsaMap([x + p, x * p])
    np.testing.assert_allclose(m.evaluate([[1, 2], [3, 4]]), [[3, 2], [7, 12]])
    np.testing.assert_allclose(m.evaluate([1, 2], np.empty((3, 0))), [[3, 2]] * 3)


def test_complex_evaluation_and_promotion() -> None:
    d = Descriptor(('x',), order=4, param_names=('k',), param_order=2)
    x = d.var('x')
    k = d.param('k')
    f = x**2 + k * x
    c = ComplexTpsa.from_tpsa(f)
    c.const_part = 1j
    assert isinstance(c.evaluate([2], [3]), complex)
    assert c.evaluate([2], [3]) == 10 + 1j
    points = np.array([[1 + 2j], [3 - 1j]])
    expected = points[:, 0] ** 2 + 2 * points[:, 0]
    np.testing.assert_allclose(c.evaluate(points, [2]), expected + 1j)
    with pytest.warns(UserWarning, match='Assigning complex values to a real Tpsa'):
        actual = f.evaluate(points, [2])
    np.testing.assert_allclose(actual, expected)
    assert f.const_part == 0
    assert isinstance(f.evaluate([2 + 0j], [3]), float)
    tensor = TpsaTensor([f, x, k])
    with pytest.warns(UserWarning, match='Assigning complex values to a real TpsaTensor'):
        actual = tensor.evaluate(points, [2])
    np.testing.assert_allclose(actual, np.column_stack((expected, points[:, 0], [2, 2])))
    assert not tensor.is_complex
    np.testing.assert_allclose(tensor.to_complex().evaluate(points, [2]), actual)
    with pytest.warns(UserWarning, match='Assigning complex values to a real Tpsa'):
        np.testing.assert_allclose(f.evaluate([2], [[1j], [2j]]), [4 + 2j, 4 + 4j])


def test_invalid_evaluation_shapes() -> None:
    d = Descriptor(('x', 'p'), order=4, param_names=('k',), param_order=2)
    x, _ = d.vars()
    with pytest.raises(ValueError, match='Expected 2 variable values, got 1'):
        x.evaluate([[1], [2]])
    with pytest.raises(ValueError, match='Expected 1 parameter values, got 2'):
        x.evaluate([1, 2], [3, 4])
    with pytest.raises(ValueError, match='last axis'):
        x.evaluate(1)
    with pytest.raises(ValueError, match='shape mismatch'):
        x.evaluate(np.zeros((2, 2)), np.zeros((3, 1)))
