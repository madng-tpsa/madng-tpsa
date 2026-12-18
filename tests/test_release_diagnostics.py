import numpy as np
import pytest

from madng_tpsa import Descriptor, TpsaMap, TpsaTensor, lie_exp, lie_log_generator


def test_affine_matrix_factory():
    d = Descriptor(('x', 'px'), 4, param_names=('k',))
    a = np.array([[1, 2j], [3, 4]])
    b = np.array([1, -2])
    m = TpsaMap.from_matrix(a, d, offset=b, order=2)
    np.testing.assert_array_equal(m.linear_coefficients, a)
    np.testing.assert_array_equal(m.const_part, b)
    np.testing.assert_allclose(m.evaluate([2, 3]), a @ [2, 3] + b)
    assert all(t.truncation_order == 2 for t in m.flat)
    assert m.is_complex
    with pytest.raises(ValueError):
        TpsaMap.from_matrix(np.eye(3), d)


@pytest.mark.parametrize('norm', ['max_abs', 'frobenius', 'relative_frobenius', 'spectral'])
def test_batched_symplectic_residual(norm):
    d = Descriptor(('x', 'px'), 4)
    x, px = d.vars()
    m = TpsaMap([x, px * (1 + x)])
    points = np.array([[[0.0, 1.0], [2.0, 3.0]], [[1.0, 2.0], [3.0, 4.0]]])
    expected = np.array([[m.non_symplectic_residual(p, norm=norm) for p in row] for row in points])
    np.testing.assert_allclose(m.non_symplectic_residual(points, norm=norm), expected)
    assert m.non_symplectic_residual(points, norm=norm).shape == (2, 2)  # ty: ignore[unresolved-attribute]


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_nonfinite_map_rejected(value):
    d = Descriptor(('x', 'px'), 3)
    m = TpsaMap(d.vars())
    m[0].set((1, 0), value)
    with pytest.raises(ValueError, match='nonfinite'):
        m.non_symplectic_residual()
    with pytest.raises(ValueError, match='nonfinite'):
        m.non_symplectic_coeffs_by_degree()


def test_pair_factors_weighted_symplecticity():
    d = Descriptor(('x', 'px', 'y', 'py'), 3)
    x, px, y, py = d.vars()
    # Shear from Hamiltonian x*y; unequal pair weights are essential.
    m = TpsaMap([x, px + 2 * y, y, py + 3 * x])
    factors = (2.0, 3.0)
    assert m.non_symplectic_residual(pair_factors=factors) < 1e-13
    assert m.non_symplectic_residual() > 0.5
    errors, _ = m.non_symplectic_coeffs_by_degree(pair_factors=factors)
    assert max(errors.values(), default=0.0) < 1e-13


def test_heterogeneous_order_operations():
    d = Descriptor(('x', 'px'), 4)
    x, px = d.vars()
    m = TpsaMap([x.truncate(1), px + x**3])
    assert tuple(m.truncate(2).truncation_orders) == (1, 2)
    assert m.homogeneous(3)[0].is_zero()
    assert m.clear_order(3)[0] == x
    errors, _ = m.non_symplectic_coeffs_by_degree()
    assert max(errors.values(), default=0.0) < 1e-13


def test_lossless_serialisation():
    d = Descriptor(('x', 'px'), 4)
    x, px = d.vars()
    for f in (x + 1e-30 * px, x + 1e-30j * px):
        restored = type(f).from_json(f.to_json())
        assert restored.get((0, 1)) == f.get((0, 1))
        t = TpsaTensor([f, f.truncate(2)])
        restored_t = TpsaTensor.from_json(t.to_json())
        assert restored_t[0].get((0, 1)) == f.get((0, 1))  # ty: ignore[unresolved-attribute]
        assert tuple(restored_t.truncation_orders) == (4, 2)


def test_log_poisson_extended_order():
    d = Descriptor(('x', 'px'), 4)
    x, px = d.vars()
    m = TpsaMap([x, px + x**4])
    f = lie_log_generator(m, extend_order=True)
    assert f.descriptor.order >= 5
    reconstructed = lie_exp(f).change_descriptor(d, truncate=True)
    assert reconstructed.is_close(m)
