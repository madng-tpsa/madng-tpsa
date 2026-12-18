"""Specialised first-order coefficient access and lazy map parameter identities."""

import numpy as np
import pytest

from madng_tpsa import Descriptor, TpsaMap, TpsaTensor, compose


@pytest.mark.parametrize('complex_', [False, True])
def test_linear_blocks_preserve_polynomials(complex_):
    d = Descriptor(('x', 'p'), 3, param_names=('k', 'j'))
    a = d.complex_zero() if complex_ else d.zero()
    a.set((2, 0, 0, 0), 7)
    a.const_part = 5
    b = a.copy()
    tensor = TpsaTensor([[a, b], [a, b]], copy=False)
    view = tensor.transpose()
    ptrs = [tt.ptr for tt in view.flat]
    value = 2 + 3j if complex_ else 2
    view.linear_coefficients = [value, 4]
    view.linear_param_coefficients = [1, 2]
    np.testing.assert_array_equal(view.linear_coefficients, np.broadcast_to([value, 4], (2, 2, 2)))
    np.testing.assert_array_equal(
        view.linear_param_coefficients, np.broadcast_to([1, 2], (2, 2, 2))
    )
    for tt in view.flat:
        assert tt.const_part == 5
        assert tt.get((2, 0, 0, 0)) == 7
        assert tt.grad() == [value, 4]
        assert tt.param_grad() == [1, 2]
    assert [tt.ptr for tt in view.flat] == ptrs
    coefficients = a.linear_coefficients
    coefficients[:] = 0
    assert a.grad() == [value, 4]
    a.linear_coefficients = 0
    a.linear_param_coefficients = 0
    assert a.degree == 2
    assert a.monomial_coeffs() == {(0, 0, 0, 0): 5, (2, 0, 0, 0): 7}


@pytest.mark.parametrize('complex_', [False, True])
@pytest.mark.parametrize('with_params', [False, True])
def test_origin_jacobian_and_lazy_parameter_identities(complex_, with_params):
    d = Descriptor(('x', 'p'), 3, param_names=('k', 'j') if with_params else ())
    m = TpsaMap(d)
    if complex_:
        m = m.to_complex()
    assert m._params is None
    m.linear_coefficients = [[2, 3], [4, 5]]
    if with_params:
        m.linear_param_coefficients = [[1, 2], [3, 4]]
    else:
        m.linear_param_coefficients = np.empty((2, 0))
    np.testing.assert_array_equal(m.evaluate_jacobian(), m.linear_coefficients)
    np.testing.assert_array_equal(m.evaluate_jacobian(wrt='params'), m.linear_param_coefficients)
    np.testing.assert_array_equal(
        m.evaluate_jacobian(wrt='all'),
        np.concatenate((m.linear_coefficients, m.linear_param_coefficients), axis=1),
    )
    assert m._params is None
    ptrs = m.pointer_array_with_params
    params = m._params
    assert params is not None
    assert len(params) == d.num_params
    assert m.pointer_array_with_params[0] == ptrs[0]
    assert m._params is params
    for i, param in enumerate(params):
        assert ptrs[d.num_vars + i] == param.ptr
        assert param.param_grad() == list(np.eye(d.num_params)[i])
    identity = TpsaMap(d)
    restored = compose(m, identity)
    np.testing.assert_array_equal(
        restored.evaluate_jacobian(wrt='all'), m.evaluate_jacobian(wrt='all')
    )


def test_linear_block_validation_is_atomic():
    d = Descriptor(('x', 'p'), 3, param_names=('k',))
    a = d.var('x')
    b = d.zero(order=0)
    tensor = TpsaTensor([a, b], copy=False)
    np.testing.assert_array_equal(tensor.linear_coefficients, [[1, 0], [0, 0]])
    with pytest.raises(IndexError, match='truncation order'):
        tensor.linear_coefficients = [[3, 4], [5, 6]]
    assert a.grad() == [1, 0]
    with pytest.raises(TypeError, match='complex coefficients'):
        a.linear_coefficients = [1, 2j]
    with pytest.raises(ValueError):
        a.linear_coefficients = [1, 2, 3]
    assert a.grad() == [1, 0]


def test_linear_blocks_bypass_arbitrary_index_dispatch(monkeypatch):
    from madng_tpsa._tpsa_base import _TpsaBase

    def unexpected(*_args, **_kwargs):
        pytest.fail('First-order block used arbitrary-index dispatch')

    monkeypatch.setattr(_TpsaBase, '_normalise_coefficient_indices', unexpected)
    monkeypatch.setattr(_TpsaBase, '_coefficient_runs', unexpected)
    d = Descriptor(('x', 'p'), 2, param_names=('k',))
    m = TpsaMap(d)
    m.linear_coefficients = [[2, 0], [0, 3]]
    m.linear_param_coefficients = [[4], [5]]
    m.x.linear_coefficients = [6, 7]
    m.x.linear_param_coefficients = [8]
    np.testing.assert_array_equal(m.evaluate_jacobian(wrt='all'), [[6, 7, 8], [0, 3, 5]])
