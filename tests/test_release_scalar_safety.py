import subprocess
import sys

import numpy as np
import pytest

from madng_tpsa import ComplexTpsa, Descriptor, Tpsa


@pytest.mark.parametrize('scalar', [np.complex64(1 + 2j), np.complex128(1 + 2j), 1 + 2j])
def test_complex_scalars_are_not_cast_to_real(scalar):
    d = Descriptor(('x',), 3, param_names=('k',))
    x = d.var('x')
    f = 2 + x
    for result, expected in [
        (f + scalar, 2 + scalar),
        (scalar + f, scalar + 2),
        (f - scalar, 2 - scalar),
        (scalar - f, scalar - 2),
        (f * scalar, 2 * scalar),
        (scalar * f, scalar * 2),
        (f / scalar, 2 / scalar),
        (scalar / f, scalar / 2),
        (f**scalar, 2**scalar),
        (scalar**f, scalar**2),
    ]:
        assert isinstance(result, ComplexTpsa)
        assert result.const_part == pytest.approx(expected)
    assert isinstance(d.var(1, scalar), ComplexTpsa)
    assert isinstance(d.param(1, scalar), ComplexTpsa)
    assert isinstance(d.constant(scalar), ComplexTpsa)
    assert isinstance(d.constant(np.float64(2)), Tpsa)
    with pytest.raises(TypeError, match='complex'):
        f.const_part = scalar
    with pytest.raises(TypeError, match='complex'):
        f.set((1, 0), scalar)
    with pytest.raises(TypeError, match='complex'):
        f.set_coefficients([(1, 0)], np.array([scalar], dtype=object))
    assert f.const_part == 2


def test_promotion_preserves_active_order_and_ownership():
    d = Descriptor(('x',), 4)
    x = d.var('x', order=2)
    c = x.to_complex()
    assert c.truncation_order == 2
    assert c.real() == x
    assert c.imag().is_zero()
    c.const_part = 2j
    assert x.const_part == 0


@pytest.mark.parametrize(
    'code',
    [
        'Descriptor(0, 2)',
        'Descriptor(-1, 2)',
        'Descriptor(True, 2)',
        'Descriptor((1,), 2)',
        'Descriptor(("",), 2)',
        'Descriptor("x", 2)',
        'Descriptor(1, 1.5)',
        'Descriptor(1, 255)',
        'Descriptor(1, 2, max_orders=[1.5])',
        'd.var(0)',
        'd.var(2)',
        'd.var(1.5)',
        'd.param(0)',
        'd.param(2)',
        'd.zero(order=-1)',
        'd.zero(order=3)',
        'd.complex_zero(order=3)',
        'x ** -1',
        'x ** 0.5',
        '0 ** x',
    ],
)
def test_invalid_input_does_not_abort_process(code):
    script = f"""from madng_tpsa import Descriptor
D = Descriptor
d = D(1, 2, param_names=1)
x = d.var(1)
for _ in range(3):
    try:
        {code}
    except (ValueError, TypeError, ZeroDivisionError, OverflowError):
        pass
    else:
        raise AssertionError('Input should have been rejected')
    assert (x*x).get((2, 0)) == 1
"""
    completed = subprocess.run(
        [sys.executable, '-c', script], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
