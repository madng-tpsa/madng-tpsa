Functional composition
======================

Use :func:`madng_tpsa.composition.compose` for ordinary mathematical
composition, from right to left. With three operands the result is
:math:`A\circ(B\circ C)`, not :math:`(A\circ B)\circ C`.

.. code-block:: python

   from madng_tpsa import Descriptor, TpsaMap, compose, exp_poisson

   d = Descriptor(('q', 'p'), order=4)
   q, p = d.vars()
   M = TpsaMap([q + p, p])
   N = TpsaMap([q, p + q**2])
   f = q**2 + p
   assert compose(f, M, N).is_close(compose(f, compose(M, N)))

Every inner operand must be a coordinate map. The outer operand may also
be a scalar or a tensor. A vector field is deliberately excluded: use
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
``full_order=True`` selects the common descriptor's order at each step.
Unknown coefficients cannot be recovered by changing the allocation order.
Truncated composition is not associative in general, particularly when a
map has nonzero constants or heterogeneous component orders.
``M.composition_power(n)`` uses the same right-associated convention, with
binary exponentiation only when the stored algebra makes regrouping valid
(up to floating-point roundoff).

Lie exponentials
----------------

The function ``exp_poisson(f)`` produces the concrete coordinate map
:math:`\exp(:f:)I` in the MAD-NG convention. It is not the scalar exponential
``f.exp()`` or a proxy. This permits ordinary composition of Lie maps:

.. code-block:: python

   E = exp_poisson(q**3 / 3)
   E_inv = exp_poisson(-q**3 / 3)
   conjugated = compose(E_inv, M, E)
   # Experimental: E_inv ** M ** E

``compose(M, E)`` is the pullback of the map M along E, with the order and
stored-polynomial qualifications described above. Specify ``pair_factors``
when using a non-canonical constant pairwise Poisson tensor.

API reference
-------------

.. autofunction:: madng_tpsa.composition.compose

.. autofunction:: madng_tpsa.composition.exp_poisson
