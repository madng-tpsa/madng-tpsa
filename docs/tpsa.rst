Tpsa
====

A :class:`~madng_tpsa.tpsa.Tpsa` is a real truncated multivariate Taylor
series backed by MAD-NG's GTPSA implementation.

Descriptors, variables, and parameters
--------------------------------------

Every TPSA belongs to one :class:`~madng_tpsa.descriptor.Descriptor`.
The descriptor fixes the independent variables, optional external parameters,
and truncation orders.

.. code-block:: python

   descriptor = Descriptor(
       var_names=['x', 'px'],
       order=4,
       param_names=['k1', 'k2'],
       param_order=2,
   )

   x, px = descriptor.vars()
   k1, k2 = descriptor.params()

Full monomial tuples contain variable exponents followed by parameter
exponents. For the descriptor above, ``(2, 1, 0, 1)`` means
:math:`x^2 p_x k_2`.

Expansion values
----------------

.. code-block:: python

   x = descriptor.var('x', 1.5)

The resulting TPSA has constant part ``1.5`` and first-order coefficient one in
``x``. Formal TPSA variables can therefore be interpreted as deviations from
the selected expansion point.

Coefficients
------------

.. code-block:: python

   f = 2 + x*px + k1*x + k2
   print(f)
   # Tpsa({(0, 0, 0, 0): 2.0, (0, 1, 0, 0): 1.5, (0, 0, 1, 0): 1.5,
   #       (0, 0, 0, 1): 1.0, (1, 1, 0, 0): 1.0, (1, 0, 1, 0): 1.0})
   print(f.const_part)  # 2.0
   print(f[(1, 1, 0, 0)])  # 1.0
   print(f.coefficient((1, 1, 0, 0)))  # 1.0
   print(f.monomial_coeffs())
   # {(0, 0, 0, 0): 2.0, (0, 1, 0, 0): 1.5, (0, 0, 1, 0): 1.5,
   #  (0, 0, 0, 1): 1.0, (1, 1, 0, 0): 1.0, (1, 0, 1, 0): 1.0}
   print(f.to_dict())
   # {'__class__': 'Tpsa',
   #  'descriptor': {'__class__': 'Descriptor',
   #   'var_names': ('x', 'px'),
   #   'param_names': ('k1', 'k2'),
   #   'order': 4,
   #   'param_order': 2,
   #   'max_orders': None},
   #  'truncation_order': 4,
   #  '[0, 0, 0, 0]': 2.0,
   #  '[0, 1, 0, 0]': 1.5,
   #  '[0, 0, 1, 0]': 1.5,
   #  '[0, 0, 0, 1]': 1.0,
   #  '[1, 1, 0, 0]': 1.0,
   #  '[1, 0, 1, 0]': 1.0}

Stored numbers are Taylor coefficients, not raw higher derivatives.

Invalid monomial lengths and monomials outside the descriptor or allocated
TPSA order are rejected before entering the native GTPSA API.

Differentiation and parameter derivatives
-----------------------------------------

.. code-block:: python

   print(f.derivative('x'))
   # Tpsa({(0, 1, 0, 0): 1.0, (0, 0, 1, 0): 1.0})
   print(f.derivative('k1'))
   # Tpsa({(0, 0, 0, 0): 1.5, (1, 0, 0, 0): 1.0})
   print(f.grad())  # [0.0, 1.5]
   print(f.param_grad())  # [1.5, 1.0]

``grad()`` and ``param_grad()`` are first-order coefficients at the expansion
point. They are not replacements for ``derivative(...)`` when the full
polynomial derivative is required.

Order operations
----------------

.. code-block:: python

   print(f.homogeneous(3))  # Tpsa({})
   print(f.truncate(3))
   # Tpsa({(0, 0, 0, 0): 2.0, (0, 1, 0, 0): 1.5, (0, 0, 1, 0): 1.5,
   #       (0, 0, 0, 1): 1.0, (1, 1, 0, 0): 1.0, (1, 0, 1, 0): 1.0})
   print(f.clear_order(2))
   # Tpsa({(0, 0, 0, 0): 2.0, (0, 1, 0, 0): 1.5, (0, 0, 1, 0): 1.5,
   #       (0, 0, 0, 1): 1.0})

``truncation_order`` is the allocated order; ``degree`` is the highest order
currently populated by a non-zero coefficient. The descriptor's ``order``
is the maximum order of its algebra, not necessarily the active order of
an individual TPSA. Composition uses the common descriptor order by default;
substitution and basis changes preserve active order by default. See
:ref:`composition-order`.

Numerical evaluation
--------------------

A scalar TPSA can be evaluated directly, without wrapping it in a tensor.
The last axis of each argument contains coordinates in descriptor order;
leading axes broadcast together. Omitted variable or parameter groups are
set to zero.

.. code-block:: python

   from madng_tpsa import Descriptor

   d = Descriptor(('x',), order=4, param_names=('k',), param_order=2)
   x = d.var('x')
   k = d.param('k')
   f = x**2 + k*x
   assert f.evaluate([2], [3]) == 10.
   assert f.evaluate([2]) == 4.
   print(f.evaluate([[1], [2], [3]], [3]))  # [ 4. 10. 18.]

One point returns a Python float or complex; a batch returns a NumPy array
with the broadcast batch shape. See :ref:`batched-evaluation` for more
examples, including complex inputs and evaluation on independent grids.

Changing coordinates
--------------------

Use ``change_basis()`` to replace a coordinate by a callable in new
coordinates and construct the corresponding descriptor automatically:

.. code-block:: python

   d = Descriptor(('x',), order=6)
   x = d.var('x')
   f = (x**2).truncate(2)
   a = f.change_basis({'x': lambda u: u + u**2})
   b = f.change_basis({'x': lambda u: u + u**2}, full_order=True)
   assert a.truncation_order == 2
   assert b.truncation_order == 6

The new TPSAs have their own coefficient storage. See :ref:`coordinate-basis`
for multidimensional transformations, parameters, complex promotion, and the
rules for inferring coordinate names and preserving truncation order.

Poisson brackets
----------------

For variables ordered ``(q1, p1, q2, p2, ...)``:

.. code-block:: python

   descriptor = Descriptor(var_names=['q', 'p'], order=5)
   q, p = descriptor.vars()
   assert q.poisson_bracket(p).const_part == 1

Descriptor parameters are excluded from the canonical pairs.

Formatting
----------

.. code-block:: python

   f.format('code')
   f.format('math')
   f.format('table')
   f.format(coeff_spec='.8g')

``'math'`` returns a ``LatexExpression`` with rich-display support for
notebooks (and raw LaTeX in a terminal). See :doc:`formatting` for coefficient
precision, action and phasor notation, and display options.

In-place mutation and bulk coefficients
---------------------------------------

``a.copy_from(b)`` assigns polynomial values while preserving the descriptor,
allocated order, and native pointer of ``a``. ``a.copy_from(5)`` replaces the
entire polynomial with a constant; ``a.const_part = 5`` changes only its
constant coefficient. In-place arithmetic (``+=``, ``-=``, ``*=``, ``/=``,
``**=``) retains the destination allocation. A descriptor conversion that
would lose nonzero terms is rejected; explicit assignment truncation requires
``copy_from(..., truncate=True)``. Ordinary arithmetic still truncates to the
algebra defined by the descriptor.

Use ``get_coefficients`` and ``set_coefficients`` with monomial exponent
vectors, or the corresponding ``*_by_index`` methods for precomputed native
indices. ``method='auto'`` chooses individual or contiguous native calls;
``'scalar'`` and ``'block'`` give explicit control. The numerical arrays
``linear_coefficients`` and ``linear_param_coefficients`` can be read or set
without changing the pointer or unrelated coefficients.

API reference
-------------

.. autoclass:: madng_tpsa.tpsa.Tpsa
   :members:
   :inherited-members:
   :special-members: __neg__, __add__, __sub__, __mul__, __truediv__, __pow__, __getitem__, __setitem__
