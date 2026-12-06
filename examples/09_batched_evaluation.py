"""Numerical evaluation of scalar, tensor and map TPSAs on broadcast grids."""

from __future__ import annotations

import numpy as np

from madng_tpsa import ComplexTpsa, Descriptor, TpsaMap, TpsaTensor

d = Descriptor(('x', 'p'), order=4, param_names=('k',), param_order=2)
x, p = d.vars()
k = d.param('k')
f = 2 + x**2 + p * k

# Scalar evaluation returns a Python scalar for one point.
assert f.evaluate([2, 3], [4]) == 18.0
assert f.evaluate([2, 3]) == 6.0  # Missing parameters are evaluated at zero.
assert f.evaluate() == 2.0
print('Single point:', f.evaluate([2, 3], [4]))

# Each last axis lists descriptor coordinates; leading axes are batch axes.
points = np.array([[1.0, 2.0], [3.0, 4.0]])
assert np.allclose(f.evaluate(points, [5]), [13.0, 31.0])
assert np.allclose(f.evaluate([2, 3], [[1], [2], [3]]), [9.0, 12.0, 15.0])

# Independent grids of two phase-space points and three knob settings.
variables = points[:, None, :]  # (2, 1, 2)
parameters = np.array([1.0, 2.0, 3.0])[None, :, None]  # (1, 3, 1)
values = f.evaluate(variables, parameters)  # (2, 3)
xx, pp, kk = np.broadcast_arrays(variables[..., 0], variables[..., 1], parameters[..., 0])
assert isinstance(values, np.ndarray)
assert values.shape == (2, 3)
np.testing.assert_allclose(values, 2 + xx**2 + pp * kk)
print('Scalar grid:', values)

# The batch axes precede the tensor's logical axes in the result.
t = TpsaTensor([[x + k, p, x * p], [x**2, p * k, k**2]])
actual = t.evaluate(variables, parameters)
assert actual.shape == (2, 3, 2, 3)
expected = np.stack((xx + kk, pp, xx * pp, xx**2, pp * kk, kk**2), axis=-1)
np.testing.assert_allclose(actual, expected.reshape(2, 3, 2, 3))
np.testing.assert_allclose(t.T.evaluate(variables, parameters), actual.swapaxes(-1, -2))
assert t.evaluate(np.empty((0, 2))).shape == (0, 2, 3)
print('Tensor grid shape:', actual.shape)

# Maps have one output per variable, so their output axis is last.
m = TpsaMap([x + p + k, x * p])
map_values = m.evaluate(variables, parameters)
assert map_values.shape == (2, 3, 2)
np.testing.assert_allclose(map_values[..., 0], xx + pp + kk)
np.testing.assert_allclose(map_values[..., 1], xx * pp)

# Explicit promotion avoids the warning issued for evaluating a real TPSA
# at genuinely complex points. The real input remains unchanged.
c = ComplexTpsa.from_tpsa(f)
complex_points = np.array([[1 + 2j, 2], [3 - 1j, 4]])
np.testing.assert_allclose(c.evaluate(complex_points, [5]), [9 + 4j, 30 - 6j])
print('Complex values:', c.evaluate(complex_points, [5]))
assert f.const_part == 2.0
