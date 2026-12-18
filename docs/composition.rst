Functional composition
======================

Use :func:`madng_tpsa.composition.compose` for ordinary mathematical
composition, from right to left. With three operands the result is
:math:`A\circ(B\circ C)`, not :math:`(A\circ B)\circ C`.

.. code-block:: python

   from madng_tpsa import Descriptor, TpsaMap, compose, hamiltonian_flow, lie_exp

   d = Descriptor(('q', 'p'), order=4)
   q, p = d.vars()
   M = TpsaMap([q + p, p])
   N = TpsaMap([q, p + q**2])
   f = q**2 + p
   assert compose(f, M, N).is_close(compose(f, compose(M, N)))

At least two operands are required. Every inner operand must be a coordinate
map. The outer operand may also be a scalar or a tensor. A vector field is deliberately excluded: use
``F.substitute(M.components)`` for componentwise substitution, which is not
geometrical transport of a vector field.

Descriptors are aligned by name. Each binary step allows equal variable sets
(including reordered labels), or one variable set that is a subset of the
other. A missing map output becomes an identity coordinate. A scalar or
ordinary tensor does not gain output components. Parameter names are unioned
and carried through unchanged. The outer operand's coordinate ordering is
retained, followed by missing names. For partially overlapping but incomparable
variable sets, explicitly extend the maps to a common descriptor first.
Use ``change_basis()`` for coordinate renaming or nonlinear reparametrisation.

.. warning::

   The ``**`` operator for composition is experimental. Prefer ``compose()``.
   ``A ** B ** C`` means ``compose(A, B, C)`` when B and C are maps;
   scalar-to-scalar exponentiation retains its usual meaning. There is no
   reversed operator and no operator for composition powers. In-place
   ``**=`` with a map rebinds to the new result, rather than mutating a map.

Each binary step uses the order policy in :ref:`composition-order`.
By default, ``full_order=True`` selects the common descriptor's order at
each step. Use ``full_order=False`` to retain outer component orders.
A warning is issued for differing active orders or descriptor orders in
the supplied operands, irrespective of the chosen policy. Implicit
parameter identities are excluded. For chains with different descriptor
limits, explicitly align to a common descriptor first if every intermediate
must use those limits.
Unknown coefficients cannot be recovered by changing the allocation order.
Truncated composition is not associative in general, particularly when a
map has nonzero constants or heterogeneous component orders.
``M.composition_power(n)`` uses the same right-associated convention, with
binary exponentiation only when the stored algebra makes regrouping valid
(up to floating-point roundoff).

Lie exponentials
----------------

The function ``lie_exp(f)`` produces the concrete coordinate map
:math:`\exp(:f:)I` in the MAD-NG convention. It is not the scalar exponential
``f.exp()`` or a proxy. This permits ordinary composition of Lie maps:

.. code-block:: python

   E = lie_exp(q**3 / 3)
   E_inv = lie_exp(-q**3 / 3)
   conjugated = compose(E_inv, M, E)
   # Experimental: E_inv ** M ** E

``lie_exp(f, M)`` directly computes the native Lie exponential applied to
M, without constructing an intermediate flow map. In the exact algebra this
is ``compose(M, lie_exp(f))``; the truncated computations need not coincide
for every generator and map. A vector field F is accepted as well:
``lie_exp(F, M)`` applies its differential operator exponential.
Specify ``pair_factors`` for scalar generators when using a non-canonical
constant pairwise Poisson tensor; vector fields already encode the factors.

Hamilton's equations use :math:`\dot z=P\nabla f`, whereas MAD-NG's
scalar Lie operator :math:`:f: = \{f,\cdot\}` corresponds to
:math:`-P\nabla f`. Thus ``hamiltonian_flow(f, t, M)`` is equivalent to
``lie_exp(-t * f, M)``. The time defaults to 1 and the map to the identity.
For example, ``hamiltonian_flow(p**2 / 2, 2)`` sends q to q + 2p.
The time must be a finite real scalar; the Hamiltonian is autonomous.

Lie logarithms
--------------

Use the external functions ``lie_log_field(M)`` and
``lie_log_generator(M)`` to recover an infinitesimal generator from a
coordinate map. The field logarithm is more general: it can represent
non-Hamiltonian transformations. The scalar logarithm additionally requires
Hamiltonian integrability with respect to the chosen Poisson tensor.

.. code-block:: python

   from madng_tpsa import lie_log_field, lie_log_generator

   f = q**3 / 30
   M = lie_exp(f)
   F = lie_log_field(M)
   recovered = lie_log_generator(M)
   assert lie_exp(F).is_close(M)
   assert lie_exp(recovered).is_close(M)

The native logarithm is iterative and is best suited to maps near the
identity. By default both functions validate reconstruction at the retained
TPSA order. The optional ``initial_guess`` is a vector field. Validation does
not establish global existence or uniqueness of a logarithm. Scalar generators
are recovered only up to a phase-space-independent integration constant.
Use the same ``pair_factors`` as for ``lie_exp``; ``extend_order=True`` permits
an extra Hamiltonian order when required to represent the logarithmic field.
See :doc:`tpsa_map` for convergence and validation details.

API reference
-------------

.. autofunction:: madng_tpsa.composition.compose

.. autofunction:: madng_tpsa.composition.lie_exp

.. autofunction:: madng_tpsa.composition.hamiltonian_flow

.. autofunction:: madng_tpsa.composition.lie_log_field

.. autofunction:: madng_tpsa.composition.lie_log_generator
