"""Ownership and copy-protocol regressions for scalar and tensor TPSAs."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from madng_tpsa import ComplexTpsa, Descriptor, TpsaMap, TpsaTensor, TpsaVector, TpsaVectorField
from madng_tpsa._cffi import ffi


@pytest.mark.parametrize('copier', [copy.copy, copy.deepcopy])
@pytest.mark.parametrize('is_complex', [False, True])
def test_python_scalar_copy_owns_independent_native_allocation(copier, is_complex):
    d = Descriptor(var_names=('q', 'p'), order=4)
    q = d.var('q')
    scalar = ComplexTpsa.from_tpsa(q) if is_complex else q
    cloned = copier(scalar)
    assert type(cloned) is type(scalar)
    assert cloned is not scalar
    assert cloned.ptr != scalar.ptr
    assert cloned.descriptor is d
    assert cloned == scalar
    assert type(scalar).from_ptr(scalar.ptr) is scalar
    assert type(cloned).from_ptr(cloned.ptr) is cloned
    cloned.const_part = 2
    assert scalar.const_part == 0
    del cloned
    assert scalar.const_part == 0


@pytest.mark.parametrize('copier', [copy.copy, copy.deepcopy])
@pytest.mark.parametrize('cls', [TpsaTensor, TpsaVector, TpsaMap, TpsaVectorField])
@pytest.mark.parametrize('is_complex', [False, True])
def test_python_tensor_copy_isolates_every_slot(copier, cls, is_complex):
    d = Descriptor(var_names=('q', 'p'), param_names=('k',), order=4)
    q = d.var('q')
    scalar = ComplexTpsa.from_tpsa(q) if is_complex else q
    tensor = cls([scalar, scalar])
    cloned = copier(tensor)
    assert type(cloned) is type(tensor)
    assert cloned.descriptor is d
    assert cloned.shape == tensor.shape
    assert cloned[0] == cloned[1] == scalar
    assert cloned[0] is not cloned[1]
    assert cloned[0] is not scalar
    assert cloned[1] is not scalar
    cloned[0].const_part = 7
    assert cloned[1].const_part == scalar.const_part == 0
    cloned[1] = cloned[0]
    assert tensor[1] is not scalar and tensor[1] == scalar


@pytest.mark.parametrize('copier', [copy.copy, copy.deepcopy])
def test_copy_of_strided_view_is_independent(copier):
    d = Descriptor(var_names=('q', 'p'), order=4)
    q, p = d.vars()
    tensor = TpsaTensor([[q, p], [q + 1, p + 2]])
    view = tensor.T[::-1]
    cloned = copier(view)
    assert cloned.shape == view.shape
    np.testing.assert_array_equal(cloned.const_part, view.const_part)
    cloned[0, 0].const_part = 9
    assert p.const_part == 0
    assert view[0, 0] is tensor[0, 1] and view[0, 0] is not p


@pytest.mark.parametrize('cls', [TpsaVector, TpsaMap, TpsaVectorField])
@pytest.mark.parametrize('is_complex', [False, True])
def test_vector_set_coefficient_preserves_allocation(cls, is_complex):
    d = Descriptor(var_names=('q', 'p'), param_names=('k',), order=4)
    q = d.var('q')
    scalar = ComplexTpsa.from_tpsa(q) if is_complex else q
    vector = cls([scalar, scalar])
    other = cls([scalar, scalar])
    basic = vector[:]
    selected = vector[[0, 1]]
    old = vector.named_components
    # Prime the packed pointer cache for a noncontiguous view.
    reversed_view = vector[::-1]
    _ = reversed_view.pointer_array
    value = 2 + 3j if is_complex else 2
    vector.set_coefficient('q', (0, 0, 0), value)
    assert vector.q.const_part == value
    assert vector.p is not scalar and vector.p == scalar
    assert scalar.const_part == 0
    assert basic[0] is vector.q
    assert old['q'] is vector.q
    assert other.q is not vector.q and other.q.const_part == 0
    assert selected[0] is not vector.q and selected[0].const_part == 0
    assert vector.pointer_array[0] == ffi.cast('void*', vector.q.ptr)
    assert reversed_view.pointer_array[1] == ffi.cast('void*', vector.q.ptr)


def test_object_array_and_flat_are_reference_snapshots():
    d = Descriptor(var_names=('q', 'p'), order=4)
    q, p = d.vars()
    tensor = TpsaTensor([q, p])
    objects = tensor.to_nparray()
    flat = tensor.flat
    assert objects.dtype == object
    assert objects[0] is flat[0] is tensor[0] and tensor[0] is not q
    objects[0] = p
    assert tensor[0] is flat[0]
    objects[1].const_part = 2
    assert tensor[1].const_part == 2 and p.const_part == 0
    tensor.const_part = [3, 4]
    assert flat[0] is tensor[0] and flat[1] is tensor[1]
    assert q.const_part == p.const_part == 0
    assert tensor[1] is not p
    constants = tensor.const_part
    constants[:] = 0
    np.testing.assert_array_equal(tensor.const_part, [3, 4])


def test_mixed_construction_promotes_only_real_inputs():
    d = Descriptor(var_names=('q', 'p'), order=4)
    q, p = d.vars()
    z = ComplexTpsa.from_tpsa(p)
    tensor = TpsaTensor([q, z])
    assert tensor[0] is not q
    assert tensor[1] is not z
    tensor[0].const_part = 1
    assert q.const_part == 0
    tensor.const_part = [2, 3]
    assert z.const_part == 0


@pytest.mark.parametrize('cls', [TpsaTensor, TpsaVector, TpsaMap, TpsaVectorField])
def test_from_dict_does_not_consume_caller_payload(cls):
    d = Descriptor(var_names=('q', 'p'), order=4)
    q, p = d.vars()
    tensor = cls([q, p])
    payload = tensor.to_dict(tol=0)
    before = copy.deepcopy(payload)
    first = cls.from_dict(payload)
    second = cls.from_dict(payload)
    assert payload == before
    assert first[0] == second[0] == q
    assert first[0] is not second[0] and first[0] is not q
    first[0].const_part = 4
    assert second[0].const_part == q.const_part == 0

    # Failure must not consume any keys either.
    bad = dict(payload, unexpected=True)
    before = copy.deepcopy(bad)
    with pytest.raises(ValueError, match='Unexpected entries'):
        cls.from_dict(bad)
    assert bad == before
