"""Shared scalar TPSA contracts, exercised for real and complex series."""

import numpy as np
import pytest

from madng_tpsa import ComplexTpsa, Descriptor, Tpsa


@pytest.fixture(params=[Tpsa, ComplexTpsa])
def scalar_cls(request):
    return request.param


def test_is_close_with_different_allocated_orders(scalar_cls):
    d = Descriptor(('x', 'px'), 4, param_names=('k',), param_order=2)
    low = scalar_cls(d, truncation_order=1)
    high = scalar_cls(d, truncation_order=4)
    coeff = 2 + 3j if scalar_cls is ComplexTpsa else 2.0
    low.set((1, 0, 0), coeff)
    high.set((1, 0, 0), coeff)
    assert low.is_close(high, atol=0, rtol=0)
    assert high.is_close(low, atol=0, rtol=0)

    high.set((0, 2, 1), 1e-8)
    for a, b in ((low, high), (high, low)):
        assert not a.is_close(b, atol=1e-9, rtol=0)
        assert a.is_close(b, atol=1e-7, rtol=0)

    other_d = Descriptor(('y', 'py'), 4, param_names=('k',), param_order=2)
    other = scalar_cls(other_d, truncation_order=1)
    other.set((1, 0, 0), coeff)
    assert d.ptr == other_d.ptr
    assert not low.is_close(other)
    assert not low.is_close(object())


def test_is_close_relative_tolerance(scalar_cls):
    d = Descriptor(('x',), 3)
    a = scalar_cls(d)
    b = scalar_cls(d)
    a.const_part = 100
    b.const_part = 110
    assert a.is_close(b, atol=0, rtol=0.095)
    assert not b.is_close(a, atol=0, rtol=0.095)


def test_is_close_between_real_and_complex_series():
    d = Descriptor(('x',), 3)
    real = d.var('x')
    complex_series = d.complex_zero()
    complex_series.set((1,), 1.0)
    assert real.is_close(complex_series, atol=0, rtol=0)
    assert complex_series.is_close(real, atol=0, rtol=0)
    complex_series.set((1,), 1 + 0.01j)
    assert not real.is_close(complex_series, atol=0.001, rtol=0)


@pytest.mark.parametrize('tol', [-1.0, np.inf, np.nan])
@pytest.mark.parametrize('name', ['atol', 'rtol'])
def test_is_close_rejects_invalid_tolerances(scalar_cls, tol, name):
    t = scalar_cls(Descriptor(1, 2))
    with pytest.raises(ValueError, match='finite and non-negative'):
        t.is_close(t, **{name: tol})


def test_change_descriptor_remaps_variables_and_parameters(scalar_cls):
    source = Descriptor(('x', 'y'), 4, param_names=('k',), param_order=2)
    target = Descriptor(('y', 'u', 'z'), 4, param_names=('h',), param_order=2)
    factor = 1 + 2j if scalar_cls is ComplexTpsa else 1.0
    coeffs = {(0, 0, 0): factor, (3, 0, 0): 2 * factor, (0, 1, 1): -factor}
    t = scalar_cls(source, truncation_order=4)
    t.update(coeffs)
    maps = {'var_name_map': {'x': 'u'}, 'param_name_map': {'k': 'h'}}
    converted = t.change_descriptor(target, **maps)
    assert type(converted) is scalar_cls
    assert converted.descriptor is target
    assert converted.truncation_order == 4
    assert converted.monomial_coeffs() == {
        (0, 0, 0, 0): factor,
        (0, 3, 0, 0): 2 * factor,
        (1, 0, 0, 1): -factor,
    }
    with pytest.raises(ValueError, match='cannot represent'):
        t.change_descriptor(target, truncation_order=2, **maps)
    truncated = t.change_descriptor(target, truncation_order=2, truncate=True, **maps)
    assert truncated.truncation_order == 2
    assert truncated.monomial_coeffs() == {(0, 0, 0, 0): factor, (1, 0, 0, 1): -factor}
    expanded = truncated.change_descriptor(target, truncation_order=4)
    assert expanded.truncation_order == 4
    assert expanded.monomial_coeffs() == truncated.monomial_coeffs()
    converted.const_part = 0
    assert t.monomial_coeffs() == coeffs


def test_change_descriptor_removing_coordinates(scalar_cls):
    source = Descriptor(('x', 'y'), 3, param_names=('k',), param_order=2)
    target = Descriptor(('x',), 3, param_names=('k',), param_order=2)
    t = scalar_cls(source)
    t.update({(1, 0, 1): 2.0, (0, 0, 0): 1.0})
    converted = t.change_descriptor(target)
    assert converted.descriptor is target
    assert converted.monomial_coeffs() == {(1, 1): 2.0, (0, 0): 1.0}
    t.set((0, 1, 0), 3.0)
    for truncate in (False, True):
        with pytest.raises(ValueError, match='Cannot remove a variable or parameter'):
            t.change_descriptor(target, truncate=truncate)


@pytest.mark.parametrize(
    'wrt, degree, expected_monomials',
    [
        ('vars', 1, ((1, 0, 0), (1, 0, 2))),
        ('params', 2, ((1, 0, 2), (0, 0, 2))),
        (('px', 'k'), 2, ((1, 0, 2), (0, 0, 2), (0, 2, 0))),
        (('k', 'px'), 2, ((1, 0, 2), (0, 0, 2), (0, 2, 0))),
    ],
)
def test_grouped_homogeneous_preserves_allocated_order(scalar_cls, wrt, degree, expected_monomials):
    d = Descriptor(('x', 'px'), 4, param_names=('k',), param_order=2)
    factor = 1 + 2j if scalar_cls is ComplexTpsa else 1.0
    monomials = ((0, 0, 0), (1, 0, 0), (1, 0, 2), (0, 0, 2), (0, 2, 0))
    coeffs = {mon: i * factor for i, mon in enumerate(monomials, start=1)}
    t = scalar_cls(d, truncation_order=4)
    t.update(coeffs)
    result = t.homogeneous(degree, wrt=wrt)
    assert type(result) is scalar_cls
    assert result.descriptor is d
    assert result.truncation_order == t.truncation_order
    assert result.monomial_coeffs() == {mon: coeffs[mon] for mon in expected_monomials}
    result.const_part = 10
    assert t.monomial_coeffs() == coeffs


def test_scalar_serialisation_with_external_descriptor(scalar_cls, tmp_path):
    d = Descriptor(('x', 'px'), 4, param_names=('k',), param_order=2)
    other = Descriptor(('y', 'py'), 4, param_names=('k',), param_order=2)
    t = scalar_cls(d, truncation_order=2)
    coeff = 2 + 3j if scalar_cls is ComplexTpsa else 2.0
    t.update({(1, 0, 1): coeff})
    payload = t.to_dict(store_descriptor=False)
    assert 'descriptor' not in payload
    restored = scalar_cls.from_dict(payload, descriptor=d)
    assert restored.descriptor is d
    assert restored.to_dict() == t.to_dict()
    with pytest.raises(ValueError, match='Descriptor is missing'):
        scalar_cls.from_dict(payload)
    with pytest.raises(ValueError, match='does not agree'):
        scalar_cls.from_dict(t.to_dict(), descriptor=other)
    with pytest.raises(ValueError, match='Truncation order is missing'):
        scalar_cls.from_dict({'__class__': scalar_cls.__name__}, descriptor=d)
    path = tmp_path / 'scalar.json'
    t.to_json(file=path, store_descriptor=False)
    restored = scalar_cls.from_json(path, descriptor=d)
    assert restored.descriptor is d
    assert restored.to_dict() == t.to_dict()


def test_grouped_homogeneous_cache_with_reordered_labels(scalar_cls):
    d1 = Descriptor(('x', 'px'), 4, param_names=('k',), param_order=2)
    d2 = Descriptor(('px', 'x'), 4, param_names=('k',), param_order=2)
    assert d1.ptr == d2.ptr
    low = scalar_cls(d1, truncation_order=1)
    low.update({(1, 0, 0): 2.0, (0, 1, 0): 3.0})
    assert low.homogeneous(1, wrt=('x',)).monomial_coeffs() == {(1, 0, 0): 2.0}

    # The same native owner now needs a larger table for the first index.
    high = scalar_cls(d1, truncation_order=4)
    coeffs = {(1, 0, 2): 5.0, (0, 1, 2): 7.0}
    high.update(coeffs)
    assert high.homogeneous(1, wrt=('x',)).monomial_coeffs() == {(1, 0, 2): 5.0}

    # The label x corresponds to a different native index in d2.
    reordered = scalar_cls(d2, truncation_order=4)
    reordered.update(coeffs)
    assert reordered.homogeneous(1, wrt=('x',)).monomial_coeffs() == {(0, 1, 2): 7.0}
    assert high.homogeneous(1, wrt=('x',)).monomial_coeffs() == {(1, 0, 2): 5.0}
    for names in (('x', 'x'), ('missing',)):
        with pytest.raises(ValueError, match='distinct known'):
            high.homogeneous(1, wrt=names)
