import numpy as np
import pytest

from madng_tpsa import Descriptor, TpsaTensor, TpsaVectorField


@pytest.mark.parametrize('complex_series', [False, True])
def test_extended_hamiltonian(complex_series):
    d = Descriptor(var_names=('x', 'px'), order=4, param_names=('k',), param_order=2)
    x, px = d.vars()
    k = d.param('k')
    a = 1 + 2j if complex_series else 1.0
    field = TpsaVectorField([0 * x, a * (x**4 + k * x * x + k * k * x * x)])
    generator = field.to_generator(extend_order=True)
    gd = generator.descriptor
    assert gd.order == 5
    assert gd.param_order == d.param_order
    q = gd.var('x')
    h = gd.param('k')
    assert generator.is_close(a * (q**5 / 5 + h * q**3 / 3 + h * h * q**3 / 3))
    assert np.isfinite(generator.norm())
    assert TpsaVectorField.from_generator(generator).change_descriptor(d).is_close(field)


@pytest.mark.parametrize('complex_series', [False, True])
def test_grouped_homogeneous_and_native_comparison(complex_series):
    d = Descriptor(var_names=('x', 'px'), order=5, param_names=('k',), param_order=3)
    x, px = d.vars()
    k = d.param('k')
    a = 1j if complex_series else 1.0
    f = a * (2 + k * k + x + k * x * x + k * k * x * x + px**3)
    assert f.homogeneous(2, wrt='vars').is_close(a * (k * x * x + k * k * x * x))
    assert f.homogeneous(2, wrt='params').is_close(a * (k * k + k * k * x * x))
    assert f.homogeneous(0, wrt='vars').is_close(a * (2 + k * k))
    assert f.homogeneous(3).is_close(a * (k * x * x + px**3))
    assert f.homogeneous(3).truncation_order == 3
    assert f.homogeneous(2, wrt='vars').truncation_order == 5
    assert (
        TpsaTensor([f, f])
        .homogeneous(2, wrt='vars')
        .is_close(TpsaTensor([a * (k * x * x + k * k * x * x)] * 2))
    )
    assert not f.is_close(f + a * 1e-3)
    assert f.homogeneous(1).is_close(f.homogeneous(1) + 0.0)
    with pytest.raises(ValueError, match='wrt'):
        f.homogeneous(2, wrt='bad')


@pytest.mark.parametrize('complex_series', [False, True])
def test_descriptor_conversion_caps_and_reordering(complex_series):
    d = Descriptor(var_names=('x', 'px'), order=4, param_names=('k',), param_order=2)
    x, px = d.vars()
    k = d.param('k')
    a = 1j if complex_series else 1.0
    f = a * (x**3 + 2 * px * k + 3 * k * k)
    e = Descriptor(var_names=('px', 'x'), order=5, param_names=('k',), param_order=2)
    converted = f.change_descriptor(e, truncation_order=5)
    p, q = e.vars()
    h = e.param('k')
    assert converted.truncation_order == 5
    assert converted.is_close(a * (q**3 + 2 * p * h + 3 * h * h))
    assert converted.change_descriptor(d).is_close(f)
    assert f.change_descriptor(d, truncation_order=4).is_close(f)
    with pytest.raises(ValueError, match='represent'):
        f.change_descriptor(d, truncation_order=2)
    assert f.change_descriptor(d, truncation_order=2, truncate=True).is_close(
        a * (2 * px * k + 3 * k * k)
    )
    no_knob = Descriptor(var_names=d.var_names, order=4)
    with pytest.raises(ValueError, match='Cannot remove'):
        f.change_descriptor(no_knob, truncate=True)
