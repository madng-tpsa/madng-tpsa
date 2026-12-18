import numpy as np
import pytest

from madng_tpsa import Descriptor, TpsaMap, TpsaTensor, compose


@pytest.mark.parametrize('complex_', [False, True])
@pytest.mark.parametrize('wrt', ['vars', 'params', 'all'])
@pytest.mark.parametrize('order', [1, 2, 3, 4])
def test_derivative_fast_path_matches_symbolic(monkeypatch, complex_, wrt, order):
    d = Descriptor(('x', 'px'), 4, param_names=('k1', 'k2'), param_order=2)
    x, px = d.vars()
    k1, k2 = d.params()
    scale = 1 + 2j if complex_ else 1.0
    f = scale * (x**3 + 3 * x * px * k1 + x * k1 * k2 + px**2 + 2 * k1**2)
    t = TpsaTensor([[f, x.truncate(1)], [px, f]])
    expected = t.derivative_tensor(order, wrt=wrt).evaluate()

    def fail(*args, **kwargs):  # noqa: ARG001
        pytest.fail('At the origin no symbolic derivative tensor should be allocated')

    monkeypatch.setattr(TpsaTensor, 'derivative_tensor', fail)
    actual = t.evaluate_derivative_tensor(order, wrt=wrt)
    np.testing.assert_allclose(actual, expected)
    batched = t.evaluate_derivative_tensor(
        order, np.zeros((2, 1, 2)), param_values=np.zeros((3, 2)), wrt=wrt
    )
    np.testing.assert_allclose(batched, np.broadcast_to(expected, (2, 3) + expected.shape))


def test_derivative_factorials_and_nonzero_point():
    d = Descriptor(('x', 'px'), 4)
    x, px = d.vars()
    t = TpsaTensor([3 * x**2 * px, x**4])
    third = t.evaluate_derivative_tensor(3)
    assert third[0, 0, 0, 1] == 6
    assert third[0, 0, 1, 0] == 6
    assert third[0, 1, 0, 0] == 6
    assert t.evaluate_derivative_tensor(4)[1, 0, 0, 0, 0] == 24
    np.testing.assert_allclose(
        t.evaluate_derivative_tensor(2, [2, 3]), t.derivative_tensor(2).evaluate([2, 3])
    )
    assert t.evaluate_derivative_tensor(2, np.zeros((2, 2)), wrt='params').shape == (2, 2, 0, 0)


def test_numerical_map_derivatives_agree_with_tensor():
    d = Descriptor(('x', 'px'), 3)
    x, px = d.vars()
    m = TpsaMap([x + px**2, px + x**3])
    np.testing.assert_allclose(m.evaluate_jacobian(), m.jacobian().evaluate())
    np.testing.assert_allclose(m.evaluate_hessian(), m.hessian().evaluate())
    np.testing.assert_allclose(m.evaluate_hessian([1, 2]), m.hessian().evaluate([1, 2]))


def test_differentiation_identities_and_poisson_jacobi():
    d = Descriptor(('x', 'px'), 6, param_names=('k',), param_order=2)
    x, px = d.vars()
    k = d.param('k')
    f, g, h = x**2 * px + k * x, x * px**2, x**2 + px**2
    for name in ('x', 'px', 'k'):
        lhs = (f * g).derivative(name)
        rhs = f.derivative(name) * g + f * g.derivative(name)
        assert lhs.is_close(rhs)
    m = TpsaMap([x + px**2, px])
    lhs = compose(f, m).derivative('px')
    rhs = compose(f.derivative('x'), m) * 2 * px + compose(f.derivative('px'), m)
    assert lhs.is_close(rhs)
    assert (f.poisson_bracket(g) + g.poisson_bracket(f)).is_zero()
    cyclic = (
        f.poisson_bracket(g.poisson_bracket(h))
        + g.poisson_bracket(h.poisson_bracket(f))
        + h.poisson_bracket(f.poisson_bracket(g))
    )
    assert cyclic.is_zero()
