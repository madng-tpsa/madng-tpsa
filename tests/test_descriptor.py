"""Tests for GTPSA descriptors."""

import gc
import json
import weakref

import numpy as np
import pytest

from madng_tpsa import ComplexTpsa, Descriptor, Tpsa, lib
from madng_tpsa.descriptor import _NativeDescriptor


def test_descriptor_is_reused():
    a = Descriptor(6, 2)
    b = Descriptor(6, 2)
    assert a is b  # GTPSA dedups equivalent descriptors
    assert a != Descriptor(6, 3)
    assert a != Descriptor(4, 2)
    assert a._owner in _NativeDescriptor._owners_by_ptr.values()


def test_descriptor_comparison_with_other_types_returns_not_implemented():
    descriptor = Descriptor(2, 3)
    assert descriptor.__eq__(object()) is NotImplemented
    assert descriptor != object()
    assert (descriptor == object()) is False


@pytest.mark.parametrize('nv, order', [(1, 1), (2, 3), (6, 4)])
def test_descriptor_queries_come_from_c(nv, order):
    d = Descriptor(nv, order)
    assert (d.num_vars, d.order) == (nv, order)
    assert (d.num_params, d.monomial_length) == (0, nv)


def test_descriptor_order_must_be_positive():
    with pytest.raises(ValueError, match='Descriptor order must be positive'):
        Descriptor(6, 0)


def test_descriptor_with_parameters():
    d = Descriptor(6, 2, param_names=2, param_order=1)
    assert (d.num_vars, d.num_params, d.param_order) == (6, 2, 1)
    assert d.monomial_length == 8
    assert "param_names=('p_1', 'p_2')" in repr(d)


def test_factories_dispatch_to_complex_tpsas():
    d = Descriptor(2, 2, param_names=2)

    assert isinstance(d.constant(1 + 2j), ComplexTpsa)
    assert isinstance(d.var(1, 1j), ComplexTpsa)
    assert isinstance(d.param(1, 1j), ComplexTpsa)
    variables = d.vars([0.0, 1j])
    parameters = d.params([0.0, 1j])
    assert isinstance(variables[0], Tpsa)
    assert isinstance(variables[1], ComplexTpsa)
    assert isinstance(parameters[0], Tpsa)
    assert isinstance(parameters[1], ComplexTpsa)
    assert [t.const_part for t in variables] == [0j, 1j]
    assert [t.const_part for t in parameters] == [0j, 1j]

    assert isinstance(d.constant(1.0), Tpsa)
    assert isinstance(d.var(1), Tpsa)
    assert isinstance(d.param(1), Tpsa)
    assert all(isinstance(t, Tpsa) for t in d.vars())
    assert all(isinstance(t, Tpsa) for t in d.params())


def test_descriptor_param_order_must_be_positive():
    with pytest.raises(ValueError, match='Descriptor parameter order must be positive'):
        Descriptor(6, 2, param_names=2, param_order=0)


def test_is_valid_monomial():
    # Never call get() beyond the order: GTPSA exit(1)s the interpreter, so this
    # predicate is the only safe way to ask.
    d = Descriptor(2, 2)
    assert d.is_valid_monomial((1, 1))
    assert not d.is_valid_monomial((2, 1))  # total order 3 > 2
    assert not d.is_valid_monomial((1, 1, 1))  # wrong length


def test_is_valid_monomial_checks_integer_type_and_byte_range():
    descriptor = Descriptor(2, 3)
    assert descriptor.is_valid_monomial(np.array([1, 0], dtype=np.int64))
    assert descriptor.is_valid_monomial(range(2))
    for invalid in (True, np.bool_(1), -1, 256, 1.5, '1'):
        assert not descriptor.is_valid_monomial((invalid, 0))


def test_monomial_index_matches_the_stored_coefficient():
    # The index is what a C loop uses with mad_tpsa_geti instead of decoding a
    # monomial per read, so it has to select the same coefficient as get().
    d = Descriptor(6, 3)
    t = d.zero()
    monomials = [
        (0, 0, 0, 0, 0, 0),
        (1, 0, 0, 0, 0, 0),
        (0, 0, 0, 0, 0, 2),
        (1, 1, 1, 0, 0, 0),
        (0, 0, 0, 0, 0, 3),
    ]
    for value, monomial in enumerate(monomials, start=1):
        t.set(monomial, float(value))
    indices = d.monomial_index(monomials)
    assert indices[0] == 0
    for value, (index, monomial) in enumerate(zip(indices, monomials, strict=True), start=1):
        assert lib.mad_tpsa_geti(t.ptr, int(index)) == float(value)
        assert t.get(monomial) == float(value)
    single = d.monomial_index(monomials[3])
    assert type(single) is int
    assert single == indices[3]


def test_monomial_index_with_parameters():
    d = Descriptor(6, 2, param_names=2, param_order=1)
    t = d.zero()
    monomial = (1, 0, 0, 0, 0, 0, 1, 0)  # one variable times one parameter
    t.set(monomial, 0.25)
    assert lib.mad_tpsa_geti(t.ptr, d.monomial_index(monomial)) == 0.25


def test_monomial_index_rejects_invalid_monomials():
    d = Descriptor(2, 2, param_names=1, param_order=1)
    with pytest.raises(ValueError, match='Invalid monomial'):
        d.monomial_index((2, 1, 0))  # total order 3 > 2
    with pytest.raises(ValueError, match='Invalid monomial'):
        d.monomial_index([(0, 0, 0), (0, 0, 2)])  # beyond param_order
    with pytest.raises(ValueError, match='Invalid monomial'):
        d.monomial_index((1, 1))  # wrong length
    with pytest.raises(TypeError, match='integers'):
        d.monomial_index((1.0, 0, 0))  # ty: ignore[no-matching-overload]
    with pytest.raises(TypeError, match='integers'):
        d.monomial_index(np.ones((1, 3), dtype=bool))
    with pytest.raises(TypeError, match='integers'):
        d.monomial_index((True, 0, 0))  # numpy would turn it into 1


def test_monomial_index_of_a_low_order_series_is_still_readable():
    # A series can be shorter than the descriptor. geti has to return 0 there
    # rather than read past the coefficients.
    d = Descriptor(6, 4)
    t = d.zero(order=1)
    index = d.monomial_index((0, 0, 0, 0, 0, 4))
    assert lib.mad_tpsa_geti(t.ptr, index) == 0.0


def test_descriptor_instances_and_from_ptr():
    d = Descriptor(6, 4)
    live = list(_NativeDescriptor._owners_by_ptr.values())
    assert d._owner in live
    assert all(isinstance(x, _NativeDescriptor) for x in live)
    # the same C pointer always wraps to the same Python object
    assert Descriptor.from_ptr(d.ptr) is d


def test_descriptor_accepts_variable_and_parameter_labels():
    d = Descriptor(var_names=['x', 'px'], order=3, param_names=['delta'])

    assert d.num_vars == 2
    assert d.num_params == 1
    assert d.var_names == ('x', 'px')
    assert d.param_names == ('delta',)
    assert d.var('px').grad() == [0.0, 1.0]
    assert d.param('delta').param_grad() == [1.0]


def test_descriptor_generates_default_labels():
    d = Descriptor(2, 3, param_names=1)

    assert d.var_names == ('v_1', 'v_2')
    assert d.param_names == ('p_1',)


def test_descriptor_accepts_per_variable_max_orders():
    d = Descriptor(var_names=['x', 'y'], order=3, max_orders=[1, 3])

    assert d.max_orders == (1, 3)
    assert d.is_valid_monomial((1, 0))
    assert not d.is_valid_monomial((2, 0))
    assert d.is_valid_monomial((0, 3))


def test_descriptor_accepts_parameter_max_orders():
    d = Descriptor(var_names=['x'], order=3, param_names=['k'], max_orders=[3, 1])

    assert d.max_orders == (3, 1)
    assert d.is_valid_monomial((1, 1))
    assert not d.is_valid_monomial((0, 2))


def test_descriptor_warns_when_max_orders_raise_order():
    with pytest.warns(UserWarning, match='Order 2 was given, but it was overridden to 4'):
        d = Descriptor(var_names=['x', 'y'], order=2, max_orders=[2, 4])

    assert d.order == 4


def test_descriptor_rejects_mismatched_label_counts():
    with pytest.raises(ValueError, match='Length of max_orders must have the length'):
        Descriptor(2, 2, param_names=1, max_orders=[1, 1])

    with pytest.raises(ValueError, match='All max_orders must be positive'):
        Descriptor(2, 2, max_orders=[1, 0])


def test_descriptor_rejects_duplicate_labels():
    with pytest.raises(ValueError, match='Variable labels must be unique'):
        Descriptor(var_names=['x', 'x'], order=2)

    with pytest.raises(ValueError, match='Parameter labels must be unique'):
        Descriptor(1, 2, param_names=['k', 'k'])


def test_descriptor_unknown_labels_raise_key_error():
    d = Descriptor(var_names=['x'], order=2, param_names=['k'])

    with pytest.raises(KeyError):
        d.var('y')
    with pytest.raises(KeyError):
        d.param('q')


def test_tpsa_keeps_descriptor_alive():
    d = Descriptor(var_names=['x'], order=2)
    descriptor_ref = weakref.ref(d)
    t = d.var('x')

    del d
    gc.collect()

    assert descriptor_ref() is t.descriptor
    assert t.descriptor.var_names == ('x',)


def test_is_valid_monomial_rejects_wrong_length():
    descriptor = Descriptor(
        var_names=['x', 'px'],
        order=3,
        param_names=['k'],
    )

    assert not descriptor.is_valid_monomial((1, 0))
    assert not descriptor.is_valid_monomial((1, 0, 0, 0))
    assert descriptor.is_valid_monomial((1, 0, 0))


def test_descriptor_to_dict():
    desc1 = Descriptor(order=5, var_names=('x', 'y'))
    dct1 = desc1.to_dict()
    assert set(dct1.keys()) == {
        '__class__',
        'order',
        'param_order',
        'var_names',
        'param_names',
        'max_orders',
    }
    assert dct1['__class__'] == 'Descriptor'
    assert dct1['order'] == 5
    assert dct1['param_order'] == 0
    assert dct1['var_names'] == ('x', 'y')
    assert dct1['param_names'] == ()
    assert dct1['max_orders'] is None
    desc1_copy1 = Descriptor.from_dict(dct1)
    assert desc1_copy1 is desc1
    # Test json serialisation
    desc1_copy2 = Descriptor.from_dict(json.loads(json.dumps(dct1)))
    assert desc1_copy2 is desc1

    desc2 = Descriptor(order=5, var_names=('x', 'y'), max_orders=(3, 4))
    dct2 = desc2.to_dict()
    assert set(dct2.keys()) == {
        '__class__',
        'order',
        'param_order',
        'var_names',
        'param_names',
        'max_orders',
    }
    assert dct2['__class__'] == 'Descriptor'
    assert dct2['order'] == 5
    assert dct2['param_order'] == 0
    assert dct2['var_names'] == ('x', 'y')
    assert dct2['param_names'] == ()
    assert dct2['max_orders'] == (3, 4)
    desc2_copy1 = Descriptor.from_dict(dct2)
    assert desc2_copy1 is desc2
    # Test json serialisation
    desc2_copy2 = Descriptor.from_dict(json.loads(json.dumps(dct2)))
    assert desc2_copy2 is desc2

    desc3 = Descriptor(order=5, var_names=('x', 'y'), param_order=2, param_names=('k1', 'k2'))
    dct3 = desc3.to_dict()
    assert set(dct3.keys()) == {
        '__class__',
        'order',
        'param_order',
        'var_names',
        'param_names',
        'max_orders',
    }
    assert dct3['__class__'] == 'Descriptor'
    assert dct3['order'] == 5
    assert dct3['param_order'] == 2
    assert dct3['var_names'] == ('x', 'y')
    assert dct3['param_names'] == ('k1', 'k2')
    assert dct3['max_orders'] is None
    desc3_copy1 = Descriptor.from_dict(dct3)
    assert desc3_copy1 is desc3
    # Test json serialisation
    desc3_copy2 = Descriptor.from_dict(json.loads(json.dumps(dct3)))
    assert desc3_copy2 is desc3

    desc4 = Descriptor(
        order=5,
        var_names=('x', 'y'),
        param_order=2,
        param_names=('k1', 'k2'),
        max_orders=(5, 4, 1, 1),
    )
    dct4 = desc4.to_dict()
    assert set(dct4.keys()) == {
        '__class__',
        'order',
        'param_order',
        'var_names',
        'param_names',
        'max_orders',
    }
    assert dct4['__class__'] == 'Descriptor'
    assert dct4['order'] == 5
    assert dct4['param_order'] == 2
    assert dct4['var_names'] == ('x', 'y')
    assert dct4['param_names'] == ('k1', 'k2')
    assert dct4['max_orders'] == (5, 4, 1, 1)
    desc4_copy1 = Descriptor.from_dict(dct4)
    assert desc4_copy1 is desc4
    # Test json serialisation
    desc4_copy2 = Descriptor.from_dict(json.loads(json.dumps(dct4)))
    assert desc4_copy2 is desc4


def test_descriptor_equality_and_hash():
    d = Descriptor(('x', 'px'), 4, param_names=('k1', 'k2'), param_order=2)
    equivalent = (
        Descriptor(['x', 'px'], 4, param_names=['k1', 'k2'], param_order=2),
        Descriptor.from_ptr(d.ptr, var_names=d.var_names, param_names=d.param_names),
        Descriptor.from_dict(json.loads(json.dumps(d.to_dict()))),
    )
    lookup = {d: 'original'}
    for other in equivalent:
        assert other is d
        assert d == other
        assert hash(d) == hash(other)
        assert lookup[other] == 'original'
    assert len({d, *equivalent}) == 1

    # Each of these descriptors has different labels, but the same native algebra.
    labelled = (
        Descriptor(('y', 'px'), 4, param_names=('k1', 'k2'), param_order=2),
        Descriptor(('px', 'x'), 4, param_names=('k1', 'k2'), param_order=2),
        Descriptor(('x', 'px'), 4, param_names=('h', 'k2'), param_order=2),
        Descriptor(('x', 'px'), 4, param_names=('k2', 'k1'), param_order=2),
    )
    for other in labelled:
        assert other.ptr == d.ptr
        assert other is not d
        assert d != other

    # The same labels do not imply equality if the native algebra differs.
    different_orders = (
        Descriptor(d.var_names, 5, param_names=d.param_names, param_order=2),
        Descriptor(d.var_names, 4, param_names=d.param_names, param_order=1),
        Descriptor(
            d.var_names, 4, param_names=d.param_names, param_order=2, max_orders=(3, 4, 2, 2)
        ),
        Descriptor(
            d.var_names, 4, param_names=d.param_names, param_order=2, max_orders=(4, 4, 1, 2)
        ),
    )
    for other in different_orders:
        assert other.ptr != d.ptr
        assert d != other


@pytest.mark.parametrize(
    'name, value',
    [
        ('var_names', ('y', 'py')),
        ('param_names', ('h',)),
        ('order', 2),
        ('param_order', 1),
        ('max_orders', (2, 2, 1)),
        ('_owner', None),
        ('_ptr', None),
        ('_tpsas', None),
        ('_complex_tpsas', None),
    ],
)
def test_descriptor_is_immutable(name, value):
    d = Descriptor(('x', 'px'), 4, param_names=('k',), param_order=2)
    before = d.to_dict()
    original_hash = hash(d)
    lookup = {d: 'original'}

    with pytest.raises(AttributeError, match='immutable'):
        setattr(d, name, value)
    with pytest.raises(AttributeError, match='immutable'):
        delattr(d, name)

    assert d.to_dict() == before
    assert hash(d) == original_hash
    assert lookup[d] == 'original'
    assert Descriptor.from_dict(before) is d
    assert Descriptor.from_ptr(d.ptr, d.var_names, d.param_names) is d


def test_immutable_descriptor_keeps_native_registries_and_caches_usable():
    variables = ['x', 'px']
    parameters = ['k']
    d = Descriptor(variables, 4, param_names=parameters, param_order=2)
    variables[0] = 'y'
    parameters[0] = 'h'
    assert d.var_names == ('x', 'px')
    assert d.param_names == ('k',)

    x = d.var('x')
    z = d.complex_zero()
    assert Tpsa.from_ptr(x.ptr) is x
    assert ComplexTpsa.from_ptr(z.ptr) is z
    assert (x**2).homogeneous(2, wrt=('x',)).monomial_coeffs() == {(2, 0, 0): 1.0}


def test_descriptor_from_ptr_validates_labels():
    d = Descriptor(('first', 'second'), 4, param_names=('knob',), param_order=2)
    other = Descriptor.from_ptr(d.ptr, ('second', 'first'), ('knob',))
    assert other.ptr == d.ptr
    assert other.var_names == ('second', 'first')
    assert Descriptor.from_ptr(d.ptr, d.var_names, d.param_names) is d
    assert Descriptor.from_ptr(d.ptr, other.var_names, other.param_names) is other

    with pytest.raises(ValueError, match='Ambiguous descriptor pointer'):
        Descriptor.from_ptr(d.ptr)
    with pytest.raises(ValueError, match='Supply both'):
        Descriptor.from_ptr(d.ptr, var_names=d.var_names)
    with pytest.raises(ValueError, match='Supply both'):
        Descriptor.from_ptr(d.ptr, param_names=d.param_names)
    with pytest.raises(ValueError, match='Native descriptor requires'):
        Descriptor.from_ptr(d.ptr, ('first',), d.param_names)
    with pytest.raises(ValueError, match='Native descriptor requires'):
        Descriptor.from_ptr(d.ptr, d.var_names, ())
    with pytest.raises(ValueError, match='both variable and parameter'):
        Descriptor.from_ptr(d.ptr, d.var_names, ('first',))


def test_descriptor_var_or_param_index():
    d = Descriptor(('x', 'px'), 3, param_names=('k', 'h'))
    for index, name in enumerate(('x', 'px', 'k', 'h'), start=1):
        assert d.var_or_param_index(name) == index
        assert d.var_or_param_index(index) == index
    with pytest.raises(KeyError):
        d.var_or_param_index('missing')
    for index in (0, -1, 5):
        with pytest.raises(ValueError, match='index out of range'):
            d.var_or_param_index(index)
    with pytest.raises(ValueError, match='one entry per parameter'):
        d.params([1.0])


@pytest.mark.parametrize('key', ['var_names', 'param_names', 'order', 'param_order', 'max_orders'])
def test_descriptor_from_dict_requires_all_fields(key):
    d = Descriptor(('x',), 3, param_names=('k',))
    payload = d.to_dict()
    del payload[key]
    with pytest.raises(ValueError, match=f'Missing required key: {key}'):
        Descriptor.from_dict(payload)


@pytest.mark.parametrize(
    'coeff, force_complex, cls',
    [
        (2.0, False, Tpsa),
        (2.0, True, ComplexTpsa),
        (2 + 3j, False, ComplexTpsa),
        (np.complex128(2 + 3j), False, ComplexTpsa),
    ],
)
def test_descriptor_polynomial(coeff, force_complex, cls):
    d = Descriptor(('x', 'px'), 4, param_names=('k',), param_order=2)
    coeffs = {(0, 0, 0): 1.0, (1, 0, 1): coeff, (0, 2, 0): -3.0}
    result = d.polynomial(coeffs, order=2, force_complex=force_complex)  # type: ignore
    assert type(result) is cls
    assert result.descriptor is d
    assert result.truncation_order == 2
    assert result.monomial_coeffs() == coeffs
    with pytest.raises(ValueError, match='degree exceeds TPSA order'):
        d.polynomial(coeffs, order=1, force_complex=force_complex)  # type: ignore
