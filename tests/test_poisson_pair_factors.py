"""Constant Poisson tensors in real, complex and mixed phasor coordinates."""

from __future__ import annotations

import pytest

from madng_tpsa import (
    ComplexTpsa,
    Descriptor,
    Tpsa,
    TpsaMap,
    TpsaVectorField,
    lie_exp,
    lie_log_generator,
)


@pytest.mark.parametrize('complex_input', [False, True])
def test_weighted_bracket(*, complex_input: bool) -> None:
    d = Descriptor(
        var_names=('hp', 'hm', 'vp', 'vm', 'zeta', 'pzeta'),
        order=5,
        param_names=('k',),
        param_order=2,
    )
    x, px, y, py, z, p = d.vars()
    k = d.param('k')
    f = k * x**2 * y + z * p
    g = px * py + p**2
    expected = -2j * (2 * k * x * y * py + k * x**2 * px) + 2 * p**2
    if complex_input:
        fc, gc = ComplexTpsa.from_tpsa(f), ComplexTpsa.from_tpsa(g)
        result = fc.poisson_bracket(gc, pair_factors=(-2j, -2j, 1))
        reverse = gc.poisson_bracket(fc, pair_factors=(-2j, -2j, 1))
        transverse = fc.poisson_bracket(gc, 2, pair_factors=(-2j, -2j))
        assert fc.poisson_bracket(gc, pair_factors=(1, 1, 1)).is_close(fc.poisson_bracket(gc))
    else:
        result = f.poisson_bracket(g, pair_factors=(-2j, -2j, 1))
        reverse = g.poisson_bracket(f, pair_factors=(-2j, -2j, 1))
        transverse = f.poisson_bracket(g, 2, pair_factors=(-2j, -2j))
        assert f.poisson_bracket(g, pair_factors=(1, 1, 1)).is_close(f.poisson_bracket(g))
    assert isinstance(result, ComplexTpsa)
    assert result.is_close(expected)
    assert reverse.is_close(-result)
    assert transverse.is_close(expected - 2 * p**2)


def test_real_factors_keep_real_type() -> None:
    d = Descriptor(4, 4)
    x, px, y, py = d.vars()
    f, g = x + 2 * y, px + 3 * py
    bracket = f.poisson_bracket(g, pair_factors=(2, 3))
    assert isinstance(bracket, Tpsa)
    assert bracket.const_part == 20
    assert f.poisson_bracket(g, pair_factors=(2, 2)).const_part == 14


def test_reduced_5d_bracket_ignores_conserved_momentum() -> None:
    d = Descriptor(5, 3)
    x, px, y, py, p = d.vars()
    f, g = p * (x + y), px + py
    assert f.poisson_bracket(g, pair_factors=(-2j, -2j)).is_close(-4j * p)


def test_madng_phasor_sign_and_lie_roundtrip() -> None:
    d = Descriptor(var_names=('hp', 'hm'), order=5)
    hp, hm = d.vars()
    f = 0.01 * (hp + hm) ** 3 / 24
    factors = (-2j,)
    field = TpsaVectorField.from_generator(f, pair_factors=factors)
    expected = 0.01j * (hp + hm) ** 2 / 4
    assert field.flat[0].is_close(expected)
    assert field.flat[1].is_close(-expected)
    assert field.to_generator(pair_factors=factors).is_close(f)
    identity = TpsaMap(d)
    mapping = lie_exp(f, identity, pair_factors=factors)
    assert mapping.is_complex
    assert mapping.is_close(lie_exp(field, identity))
    assert mapping.flat[0].is_close(hp + expected)
    assert mapping.flat[1].is_close(hm - expected)
    assert lie_log_generator(mapping, pair_factors=factors).is_close(f, atol=1e-9)


def test_mixed_field_generator_and_validation() -> None:
    d = Descriptor(
        var_names=('hp', 'hm', 'vp', 'vm', 'zeta', 'pzeta'),
        order=5,
        param_names=('k',),
        param_order=2,
    )
    x, px, y, py, z, p = d.vars()
    k = d.param('k')
    f = (1 + k) * x * px * p + y * py * p + z**2 / 2
    factors = (-2j, -2j, 1)
    field = TpsaVectorField.from_generator(f, pair_factors=factors)
    # Native sign: F_i = {f, coordinate_i}.
    for component, variable in zip(field.flat, d.vars(), strict=True):
        assert component.is_close(f.poisson_bracket(variable, pair_factors=factors))
    assert field.to_generator(pair_factors=factors).is_close(f)
    with pytest.raises(ValueError, match='Hamiltonian'):
        field.to_generator()
    recovered = field.to_generator(extend_order=True, pair_factors=factors)
    assert recovered.is_close(f.change_descriptor(recovered.descriptor))


def test_extended_order_recovers_top_degree_generator() -> None:
    d = Descriptor(2, 4)
    x, px = d.vars()
    f = (x + px) ** 4 / 16
    low = Descriptor(var_names=d.var_names, order=3)
    factors = (-2j,)
    field = TpsaVectorField.from_generator(f, pair_factors=factors).change_descriptor(low)
    recovered = field.to_generator(extend_order=True, pair_factors=factors)
    assert recovered.is_close(f.change_descriptor(recovered.descriptor))


@pytest.mark.parametrize(
    'factors', [(), (1, 1), (0,), (float('nan'),), (complex(0, float('inf')),)]
)
def test_invalid_factors(factors: tuple[float | complex, ...]) -> None:
    d = Descriptor(2, 3)
    x, px = d.vars()
    field = TpsaVectorField.from_generator(x * px)
    with pytest.raises(ValueError, match='pair_factors'):
        x.poisson_bracket(px, pair_factors=factors)
    with pytest.raises(ValueError, match='pair_factors'):
        ComplexTpsa.from_tpsa(x).poisson_bracket(ComplexTpsa.from_tpsa(px), pair_factors=factors)
    with pytest.raises(ValueError, match='pair_factors'):
        TpsaVectorField.from_generator(x * px, pair_factors=factors)
    with pytest.raises(ValueError, match='pair_factors'):
        field.to_generator(extend_order=True, pair_factors=factors)


def test_default_and_real_weighted_generator_roundtrip() -> None:
    d = Descriptor(4, 4)
    x, px, y, py = d.vars()
    f = x * px * y + py**2
    default = TpsaVectorField.from_generator(f)
    assert default.is_close(TpsaVectorField.from_generator(f, pair_factors=(1, 1)))
    assert default.to_generator().is_close(f)
    weighted = TpsaVectorField.from_generator(f, pair_factors=(2, 3))
    assert not weighted.is_complex
    assert weighted.to_generator(pair_factors=(2, 3)).is_close(f)
    assert weighted.flat[0].is_close(2 * default.flat[0])
    assert weighted.flat[3].is_close(3 * default.flat[3])
