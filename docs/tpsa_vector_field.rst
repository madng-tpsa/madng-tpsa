TpsaVectorField
===============

:class:`~madng_tpsa.vector.TpsaVectorField` represents a TPSA Hamiltonian
vector field. It subclasses :class:`~madng_tpsa.vector.TpsaVector` with one
component per *descriptor variable*. All components share the same descriptor;
mixed real and complex series are promoted to a complex vector.

Construction and coordinate ordering
------------------------------------

.. code-block:: python

   from madng_tpsa import Descriptor, TpsaVectorField

   d = Descriptor(var_names=('q', 'p'), param_names=('k',), order=5)
   q, p = d.vars()
   k = d.param('k')
   identity = TpsaVectorField(d)
   shifted = TpsaVectorField([q + k, p], descriptor=d)
   named = TpsaVectorField(p=p, q=q + k)  # reordered into descriptor variable order
   offset = TpsaVectorField(d, q=0.1)     # first output is 0.1

   assert named.component_names == ('q', 'p')
   assert named.q == q + k
   assert named.p == p

Each field has exactly ``d.num_vars`` outputs, ordered according to
``d.var_names``. The sequence constructor is **positional**; the keyword
constructor uses names and orders them by the descriptor. Unknown names are
rejected. Scalar component values are *constant output polynomials*. Missing
keyword components are set to zero. The descriptor can be inferred from TPSA
inputs, or supplied explicitly for scalar-only construction.

``field.components`` returns the tuple of component TPSAs; ``field.component_names``
returns the tuple of components; ``field.named_components`` is a read-only
*mapping of names to mutable TPSA objects*. Use positional indexing
(``field[0]``) or ``field.q`` for access. The names do not establish canonical
conjugacy.

Constant pairwise Poisson tensors
---------------------------------

Scalar Poisson brackets, generator/field conversion, and scalar Lie map
exponentials and logarithms accept the optional keyword ``pair_factors``.
For a sequence ``(w1, w2, ...)``, the Poisson tensor is block diagonal with
blocks ``wi * [[0, 1], [-1, 0]]``. Each factor is finite and nonzero; the
omitted argument retains the native canonical convention. Complex factors
promote real inputs as needed. Parameters are never paired. When a scalar
bracket uses ``num_pairs``, supply one factor for each selected leading pair.
For odd-dimensional descriptors the scalar bracket may leave the last
variable unpaired; Hamiltonian field conversion still requires even dimension.

In the Forest/MAD-NG convention ``h+ = q + i*p`` and ``h- = q - i*p``,
so ``{h+, h-} = -2i``. Each phasor pair uses ``-2j``, whereas any real
canonical pair retains a factor of ``1``. For instance, a mixed 56D
transverse-phasor/coasting-longitudinal basis uses ``(-2j, -2j, 1)``.
The scalar Hamiltonian is not multiplied by an additional overall factor.

.. code-block:: python

   from madng_tpsa import Descriptor, TpsaMap, TpsaVectorField

   d = Descriptor(var_names=('hp', 'hm'), order=5)
   hp, hm = d.vars()
   factors = (-2j,)
   f = 0.01 * (hp + hm)**3 / 24
   assert hp.poisson_bracket(hm, pair_factors=factors).const_part == -2j
   field = TpsaVectorField.from_generator(f, pair_factors=factors)
   assert field.to_generator(pair_factors=factors).is_close(f)
   m = TpsaMap(d).exp_poisson(f, pair_factors=factors)
   assert m.log_poisson(pair_factors=factors).is_close(f)

The native sign is ``F = -P grad(f)`` (equivalently ``F_i = {f, z_i}``).
The Lie gradient and vector-field Lie bracket are coordinate operations and
need no factors. The factors are not stored in a descriptor, field or map:
pass them explicitly whenever converting between scalar Hamiltonians and
fields or computing scalar Poisson brackets. Existing map symplecticity
helpers continue to use the standard canonical matrix; they are not
phasor-aware.

Conversion and inspection
-------------------------

.. code-block:: python

   named.const_part                # NumPy array of output constants
   named.coefficient('q', (1, 0, 1))
   named.set_coefficient('q', (1, 0, 1), 2.0)
   complex_field = named.to_complex()
   copy = named.copy()
   saved = named.to_dict()
   restored = TpsaVectorField.from_dict(saved)

Ownership and mutation follow :ref:`tpsa-ownership`. The field stores supplied
TPSAs by reference. The ``components`` tuple and ``named_components`` mapping
are snapshots of mutable scalar references; neither freezes coefficients.
``set_coefficient()`` and assignment to ``const_part`` modify the field by
replacing affected slots with modified TPSA copies. External scalar aliases
and advanced selections retaining old references are not updated; basic views
observe replacements. Conversely, direct scalar mutation such as
``named.p.const_part = 1`` affects all aliases of that scalar. Use
``named.copy()`` when coefficients must be independent.

.. code-block:: python

   sample = TpsaVectorField([q, p], descriptor=d)
   old = sample.p
   sample.set_coefficient('p', (0, 0, 0), 2.)
   assert old is p and p.const_part == 0.
   assert sample.p == p + 2
   assert sample.p is not old

   # Use a private scalar for an intentional shared-scalar mutation.
   private = p.copy()
   sample[1] = private
   sample.p.const_part = 3.
   assert private.const_part == 3.
   assert p.const_part == 0.

``change_descriptor`` converts a complete field to another compatible descriptor,
including the output coordinate ordering; ``extend_descriptor`` inserts identity
components for newly introduced variables. Both use descriptor variable names,
not merely the number of variables. ``homogeneous()``, ``truncate()`` and
``clear_order()`` operate on every component without modifying the original.

Evaluation, Jacobians, Hessians
-------------------------------

.. code-block:: python

   m = TpsaVectorField([q**2 + k*q + p, q*p + k], descriptor=d)
   m.evaluate((2., 3.), param_values=(4.,))  # array([15., 10.])
   m.evaluate_jacobian((2., 3.), param_values=(4.,))
   # array([[8., 1.],
   #        [3., 2.]])
   J = m.jacobian(wrt='vars')  # Shape (2, 2), TPSA-valued
   print(J)
   # TpsaTensor(shape=(2, 2), size=4, components=[2·q + k, 1, p, ...])
   H = m.hessian(wrt='all')         # Shape (2, 3, 3), TPSA-valued
   values = m.evaluate_hessian((2., 3.), param_values=(4.,), wrt='all')

Each Jacobian and Hessian is evaluated in the original descriptor's variable and parameter order.

The inherited generic methods
:meth:`~madng_tpsa.tensor.TpsaTensor.partial_derivative` and
:meth:`~madng_tpsa.tensor.TpsaTensor.derivative_tensor` cover arbitrary mixed
partial derivatives and preserve parameter dependence. See :doc:`tpsa_tensor`
and ``examples/05_tpsamap_derivatives.py``.

Polynomial substitution
-----------------------

The inherited :meth:`~madng_tpsa.tensor.TpsaTensor.substitute` method
substitutes variables and parameters componentwise, preserving the
``TpsaVectorField`` container type. For example:

.. code-block:: python

   nominal = m.substitute(None, 0.)  # Set all parameters to zero
   frozen = m.substitute(0.)        # Set all variables to zero
   swapped = m.substitute([p, q])   # Exchange the input coordinates
   shifted = m.substitute(k=k+0.1)  # Replace a named parameter

This is not a geometric pushforward or pullback; in particular, substitution
of phase-space variables need not preserve Hamiltonian structure. See
:doc:`tpsa_tensor` for the general substitution semantics.

Translation
-----------

.. code-block:: python

   field = TpsaVectorField([q + k, p], descriptor=d)
   translated = field.translate((1., 0.))  # field(q + 1, p; k)

Translation shifts the **inputs** rather than adding to the outputs. Native
MAD-NG translation is used for parameter-free descriptors; with parameters,
composition with their identity substitutions preserves symbolic dependence.

Hamiltonian fields and Lie maps
-------------------------------

Hamiltonian operations assume an **even** number of descriptor variables,
ordered in canonical pairs ``(q1, p1, q2, p2, ...)``. Names are not checked for
physical meaning. Descriptor parameters are not canonical variables.

MAD-NG's native scalar-to-field convention is
:math:`G=-S\nabla f`, implemented by
:meth:`~madng_tpsa.vector.TpsaVectorField.from_generator`. For Hamiltonian fields,
:meth:`~madng_tpsa.vector.TpsaVectorField.to_generator` reverses this conversion
up to an additive function of the descriptor parameters. With its default
``validate=True`` it rejects vector fields that cannot be reconstructed from
a scalar generator at the available TPSA order.

.. code-block:: python

   f = k * q**3 / 3
   field = TpsaVectorField.from_generator(f)
   recovered = field.to_generator()     # f, with parameter-only terms removed

``lie_bracket()`` acts on vector fields.

API reference
-------------

.. autoclass:: madng_tpsa.vector.TpsaVectorField
   :members:
   :inherited-members:
   :special-members: __getitem__, __setitem__, __getattr__, __len__, __iter__, __contains__, __neg__, __add__, __sub__, __mul__, __truediv__, __matmul__, __lshift__, __rshift__, __xor__
