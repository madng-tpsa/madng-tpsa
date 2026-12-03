import pytest

from madng_tpsa import Descriptor, TpsaTensor


@pytest.mark.parametrize('complex_series', [False, True])
def test_named_homogeneous_group(complex_series):
    d = Descriptor(
        var_names=('x', 'px', 'zeta', 'pzeta'), order=6, param_names=('k', 'h'), param_order=3
    )
    x, px, zeta, pzeta = d.vars()
    k, h = d.params()
    scale = 1j if complex_series else 1.0
    f = scale * (x * x + k * x * px + pzeta**2 * x * x + pzeta * x**3 + zeta + k * h)
    expected = scale * (x * x + k * x * px + pzeta**2 * x * x)
    assert f.homogeneous(2, wrt=('x', 'px')).is_close(expected)
    assert f.homogeneous(2, wrt=('px', 'x')).is_close(expected)
    assert f.homogeneous(0, wrt=('x', 'px')).is_close(scale * (zeta + k * h))
    assert f.homogeneous(2, wrt=('pzeta', 'k')).is_close(scale * pzeta**2 * x * x)
    assert f.homogeneous(2, wrt=('x', 'px')).truncation_order == f.truncation_order
    assert (
        TpsaTensor([f, 2 * f])
        .homogeneous(2, wrt=('x', 'px'))
        .is_close(TpsaTensor([expected, 2 * expected]))
    )
    for names in (('x', 'x'), ('unknown',)):
        with pytest.raises(ValueError, match='distinct known'):
            f.homogeneous(2, wrt=names)


def test_named_group_cache_with_labelled_descriptors():
    d1 = Descriptor(var_names=('x', 'px'), order=4, param_names=('k',), param_order=2)
    d2 = Descriptor(var_names=('q', 'p'), order=4, param_names=('h',), param_order=2)
    x, px = d1.vars()
    q, p = d2.vars()
    assert (x * x + px).homogeneous(2, wrt=('x',)).is_close(x * x)
    assert (q * q + p).homogeneous(2, wrt=('q',)).is_close(q * q)
