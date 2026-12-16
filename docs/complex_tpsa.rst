ComplexTpsa
===========

:class:`~madng_tpsa.complex_tpsa.ComplexTpsa` is the complex-coefficient
counterpart of :class:`~madng_tpsa.tpsa.Tpsa`.

.. code-block:: python

   from madng_tpsa import ComplexTpsa, Descriptor

   descriptor = Descriptor(var_names=['x', 'y'], order=4)
   x, y = descriptor.vars()

   z = ComplexTpsa.from_tpsa(x, y)   # x + 1j*y
   f = z**2 + 2*x

Mixed real/complex operations promote their result when required.

Complex TPSAs support the same coefficient, calculus, parameter-gradient,
Poisson-bracket, and order-manipulation concepts as real TPSAs. They also
support scalar and batched numerical evaluation (:ref:`batched-evaluation`)
and callable coordinate transformations (:ref:`coordinate-basis`). Basis
changes preserve the active truncation order by default and may promote
real inputs to complex results.

A useful application is the complex phasor representation used in nonlinear
normal-form calculations.

In-place mutation is different from promotion: an existing real native TPSA
cannot silently become a complex native TPSA. APIs mutating a real map should
therefore reject genuinely complex coefficients unless the map is first
promoted.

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

.. autoclass:: madng_tpsa.complex_tpsa.ComplexTpsa
   :members:
   :inherited-members:
   :special-members: __neg__, __add__, __sub__, __mul__, __truediv__, __pow__, __getitem__, __setitem__
