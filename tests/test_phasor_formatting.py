"""Formatting of signed phasor labels without changing their Python names."""

import pytest

from madng_tpsa import Descriptor, TpsaMap, TpsaTensor, TpsaVectorField, format_polynomial
from madng_tpsa.formatting import format_coord


@pytest.mark.parametrize(('plane', 'subscript'), [('x', 'ₓ'), ('y', 'ᵧ'), ('s', 'ₛ')])
def test_phasor_scalar_formatting(plane, subscript):
    names = (f'h{plane}_plus', f'h{plane}_minus')
    d = Descriptor(var_names=names, order=4)
    hp, hm = d.vars()
    plus, minus = f'h{subscript}⁺', f'h{subscript}⁻'
    assert format_coord(names[0]) == plus
    assert format_coord(names[1]) == minus
    assert hp.format() == plus
    assert hm.format() == minus
    f = hp**2 * hm
    assert f.format() == f'({plus})²·{minus}'
    assert f.format(style='code') == f'{names[0]}**2 * {names[1]}'
    assert f.format(style='math') == rf'(h_{{{plane}}}^{{+}})^{{2}} h_{{{plane}}}^{{-}}'
    assert (hm**3).format(style='math') == rf'(h_{{{plane}}}^{{-}})^{{3}}'
    assert [c.header for c in f.format(style='table').columns] == [plus, minus, 'coefficient']
    assert d.var_names == names


@pytest.mark.parametrize('container', [TpsaMap, TpsaVectorField])
def test_phasor_named_output_formatting(container):
    d = Descriptor(var_names=('hs_plus', 'hs_minus'), order=3)
    hp, hm = d.vars()
    vector = container([hp**2, hm])
    assert vector.format() == 'hₛ⁺ = (hₛ⁺)²\nhₛ⁻ = hₛ⁻'
    assert vector.format(style='code') == 'hs_plus = hs_plus**2\nhs_minus = hs_minus'
    assert vector.format(style='math') == (
        r'\begin{aligned}h_{s}^{+} &= (h_{s}^{+})^{2} \\ h_{s}^{-} &= h_{s}^{-}\end{aligned}'
    )
    table = vector.format(style='table')
    assert [c.header for c in table.columns] == ['output', 'hₛ⁺', 'hₛ⁻', 'coefficient']
    assert list(table.columns[0].cells) == ['hₛ⁺', 'hₛ⁻']
    assert TpsaTensor([hp**2]).format() == '[(hₛ⁺)²]'


def test_other_labels_and_explicit_formatting_labels():
    d = Descriptor(var_names=('x', 'px'), order=3, param_names=('heat_plus',))
    x, px = d.vars()
    k = d.param('heat_plus')
    f = x**2 * px
    assert format_polynomial(f, labels=('hx_plus', 'hx_minus', 'heat_plus')) == '(hₓ⁺)²·hₓ⁻'
    assert f.format() == 'x²·pₓ'
    assert k.format() == 'heat_plus'
    assert [c.header for c in f.format(style='table').columns] == [
        'x',
        'pₓ',
        'heat_plus',
        'coefficient',
    ]
