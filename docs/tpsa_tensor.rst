TpsaTensor
==========

:class:`~madng_tpsa.tensor.TpsaTensor` is an arbitrary-rank, row-major
container of real or complex TPSA components. A tensor's axes describe its
array shape; all polynomial components share one descriptor. A rank-one
``TpsaMap`` is a specialised subclass for full coordinate maps.

.. code-block:: python

   from madng_tpsa import Descriptor, TpsaTensor

   d = Descriptor(var_names=('q', 'p'), param_names=('k',), order=4)
   q, p = d.vars()
   k = d.param('k')
   tensor = TpsaTensor([[q**2 + k*p, p], [q*p, k*q]])
   assert tensor.shape == (2, 2)

   partial = tensor.partial_derivative('q', 'k')
   assert partial.shape == (2, 2)
   hessian = tensor.derivative_tensor(2, wrt='all')
   assert hessian.shape == (2, 2, 3, 3)

Derivatives
-----------

``partial_derivative(*wrt, orders=None)`` preserves the tensor's shape and class.
Each positional argument specifies **one direction** (a name, 1-based index,
or a unit first-order real/complex TPSA), or a ``(direction, multiplicity)``
pair. For ``(q, p; k)``, these calls all mean
:math:`\partial^3 / \partial q^2\partial k`:

.. code-block:: python

   tensor.partial_derivative(('q', 2), 'k')
   tensor.partial_derivative((1, 2), 3)
   tensor.partial_derivative(q, q, k)
   tensor.partial_derivative(orders=(2, 0, 1))

An exponent vector is supplied **only** through ``orders=``; a two-integer
positional tuple means ``(1-based index, multiplicity)`` instead. You cannot
mix ``orders=`` and positional directions. Invalid names, negative
multiplicities, booleans, and unsupported specifications raise errors.
Derivatives beyond the descriptor's representable order evaluate to zero.

``derivative_tensor(order, wrt='vars')`` appends
``order`` derivative axes, each of length equal to the number of selected
directions (specified with ``wrt``, which is ``'vars'``,
``'params'``, or ``'all'``). Original axes are left unchanged. When
``wrt='all'``, variables precede parameters in each derivative axis.

For performance and storage, the result has ``tensor.size * n**order``
component TPSAs, so high ranks can be expensive even when higher derivatives
vanish. The default ``max_components=1_000_000`` prevents unexpectedly
allocating larger tensors; a call may opt out with ``max_components=None``
only when memory requirements have been assessed. A lower limit can be
supplied for memory-sensitive work. The guard counts *TPSA objects*, not
coefficient storage: even a smaller number of high-order series can use
substantial memory.

.. _tpsa-ownership:

Ownership, aliasing and mutation
--------------------------------

.. warning::

   A TPSA is a **mutable** scalar polynomial backed by a native allocation.
   A tensor is a collection of references to these scalars. A new tensor does
   not necessarily contain new polynomials. Accidentally mutating a shared
   phase-space variable or parameter can silently affect later algebra.

There are two independent kinds of sharing:

* **Storage sharing:** basic indexing (when it returns a tensor), slicing and
  transposition share the slots holding component references. Replacing a
  slot is visible through all views of that storage.
* **Scalar sharing:** separate containers or slots may refer to the same
  mutable TPSA. Directly changing that scalar changes every alias, even if the
  containers have independent storage.

The following rules also apply to :doc:`tpsa_vector`, :doc:`tpsa_map` and
:doc:`tpsa_vector_field`. Here ``q`` and ``p`` are scalar TPSAs and ``t`` is
an arbitrary tensor with enough dimensions for the illustrated indexing.

.. list-table:: Ownership of common operations
   :header-rows: 1
   :widths: 38 27 35

   * - Operation
     - Tensor slots
     - Scalar coefficients
   * - ``TpsaTensor([q, p])``
     - New storage
     - Shared with supplied inputs
   * - ``t[i]`` (scalar result)
     - Not applicable
     - Actual stored scalar
   * - ``t[:, i]``, ``t[..., i]`` (non-scalar), ``t.T``
     - Shared with parent
     - Shared with parent
   * - ``t[..., [2, 0, 2]]``
     - New storage
     - Shared with selected source scalars
   * - ``t.flat``, ``t.to_nparray()``
     - Snapshot of references
     - Shared with source scalars
   * - ``t[i] = q``
     - Replaces selected slot
     - Stores reference to RHS
   * - ``t.const_part = value``
     - Replaces selected slots
     - New TPSAs for selected slots
   * - ``v.set_coefficient(...)``
     - Replaces one slot
     - New TPSA for that slot
   * - ``t.copy()``, ``copy.copy(t)``, ``copy.deepcopy(t)``
     - New storage
     - Independent scalar per slot

Construction and assignment
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Explicit scalar inputs are not copied, for performance. Repeated inputs
can alias one another. In mixed real/complex construction, real inputs are
promoted into newly allocated complex TPSAs; already complex inputs are
retained by reference. Numerical/default components of vectors and maps
are newly constructed.

.. code-block:: python

   a = TpsaTensor([q, p])
   assert a[0] is q
   b = a.copy()
   assert b[0] is not q
   b[0] = q                 # Introduces a new alias, even after copy()
   assert b[0] is a[0]

A basic view shares slot replacements with its parent. An advanced selection
is a new container with shared scalar references, like a NumPy object array.
Advanced indexing preserves selection order and repeated indices, but empty
selections are not supported. Assigning directly to ``a[[1, 0]]`` changes
``a``; assigning to a variable previously obtained as ``a[[1, 0]]`` changes
only that independent container's slots.

Tensor-level setters versus scalar mutation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Tensor-level setters use copy-on-modification: they copy each affected
polynomial, modify the copy and replace the corresponding slot. This is
not automatic copy-on-write for every scalar operation. It protects the
original scalars without forcing expensive copies on construction, reads,
view creation or ordinary component assignment.

.. code-block:: python

   t = TpsaTensor([[q, p], [q, p]])
   t[0].const_part = [1, 2]      # Basic view: updates the first row
   assert t[0, 0] == q + 1
   assert t[0, 1] == p + 2
   assert t[1, 0] is q         # Untouched slot still aliases q
   assert q.const_part == p.const_part == 0

   selection = t[..., [1, 0, 1]]
   selection.const_part = 7     # Changes only selection's slots
   assert t[0, 1] == p + 2

   repeated = TpsaTensor([q, q])
   repeated.const_part = [3, 4]
   assert repeated[0] == q + 3 and repeated[1] == q + 4
   assert q.const_part == 0

   # Direct scalar mutation intentionally bypasses tensor protection.
   scalar = q.copy()
   a = TpsaTensor([scalar, scalar])
   a[0].const_part = 9
   assert a[1].const_part == scalar.const_part == 9

   # A previously obtained scalar is not a live handle to the tensor slot.
   old = a[0]
   a.const_part = [1, 2]
   assert old.const_part == 9
   assert a[0] is not old

The same direct-mutation warning applies to scalar ``set()``, ``update()``,
``clear()`` and scalar coefficient assignment (``scalar[monomial] = value``).
A read-only tuple or mapping does not make the TPSAs inside immutable.
Use tensor-level setters when modifying a container; use scalar copies before
mutating a retrieved scalar if you need independence.

Copying, arrays and lifetime
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``copy()`` allocates independent native TPSAs for every logical slot (even
repeated input references), preserves the built-in container type and shares
the common descriptor (treat descriptor metadata as shared and do not
modify it in place). Python's ``copy.copy()`` and ``copy.deepcopy()`` use
this same polynomial-copy convention, rather than copying native pointer
wrappers. Internal scalar alias relationships are not reproduced in a tensor
copy. Assignment of Python names (``b = a``) does not copy anything.

``flat``, ``components`` and ``named_components`` are snapshots of references,
not live handles to storage slots. Reacquire them after a tensor-level setter
or component assignment. ``to_nparray()`` returns a NumPy object array:
reassigning its entries does not affect tensor slots, but mutating a TPSA
inside the array affects all references to that scalar. ``array.copy()``
is shallow for an object array; use ``t.copy().to_nparray()`` to isolate
coefficients. ``to_dict()`` creates a coefficient payload and ``from_dict()``
restores independent polynomials without consuming the caller's dictionary.
The numeric ``const_part`` getter, in contrast, returns an
independent NumPy array; changing it alone does not update the tensor.

.. warning::

   Native ``ptr``, ``pointer_array`` and ``pointer_array_with_params`` values
   are borrowed, not ownership transfers. Keep their owning Python objects
   alive during native calls. Reacquire pointer arrays after any slot
   replacement, including ``const_part`` and ``set_coefficient()``. Old packed
   arrays may contain dangling pointers; holding a raw CFFI array does not
   keep the TPSA allocations alive. Never free these pointers or write pointer
   array entries. Direct native coefficient writes affect shared scalar
   objects and bypass tensor-level protection. The map's appended parameter
   identities must be treated as read-only.

   ``Tpsa.from_ptr()`` and ``ComplexTpsa.from_ptr()`` return an existing wrapper
   when one is registered. To adopt a genuinely new, unwrapped native allocation,
   supply both ``become_owner=True`` and its labelled ``descriptor``. Never create another
   owner of a borrowed pointer. A native descriptor pointer does not identify
   a unique labelled Python descriptor.

Storage and conversion
----------------------

``shape``, ``rank`` and ``size`` describe the logical tensor or view.

.. code-block:: python

   row = tensor[0]              # Shared view of the first row
   snapshot = row.copy()        # Independent tensor
   data = tensor.to_dict()      # JSON-friendly coefficient payload
   restored = TpsaTensor.from_dict(data)
   complex_tensor = tensor.to_complex()
   evaluated = tensor.evaluate((1., 2.), param_values=(3.,))

``const_part`` can be assigned using scalar broadcasting or a NumPy array
matching ``shape``. It replaces modified copies as described in
:ref:`tpsa-ownership`. ``homogeneous()``, ``truncate()`` and ``clear_order()``
return new tensors. ``change_descriptor()`` converts component polynomials
to a compatible descriptor.

``compose(map)`` substitutes the full coordinate map into every component,
retaining original tensor shape. Descriptor parameters are carried through as
identity substitutions. The operator ``<<`` represents regular composition
(one can imagine it as the opening of the map's round brackets), while the
operator ``>>`` represents Dragt-style notation. The following are possible,
for ``T`` a tensor of general rank, ``M`` a map, and ``f`` a scalar function:

.. code-block:: python

   T << M  #    T(M)
   f << M  #    f(M)  (pullback defined on M)
   N << M  #    N(M)

   M >> T  #    T(M)
   M >> f  #    f(M)  (pullback defined on M)
   M >> N  #    N(M)

Tensor ``+``, ``-``, scalar ``*`` and scalar ``/`` are
componentwise operations.


.. _batched-evaluation:

Numerical evaluation and broadcasting
-------------------------------------

``evaluate(var_values=None, param_values=None)`` returns a new NumPy array
containing the numerical values of the stored polynomials. The last axis of
each input contains the variables or parameters, respectively, in descriptor
order. The preceding axes are batch axes and are broadcast together using
NumPy rules. Omitting either group sets all its coordinates to zero.

For a tensor with shape ``S`` and broadcast batch shape ``B``, the result
has shape ``B + S``. A single point has no batch axes and therefore returns
an array of shape ``S``. A scalar TPSA instead returns a Python float or
complex for one point, and an array of shape ``B`` for a batch. For a single
coordinate, still supply a last axis of length one, not a bare number.

.. code-block:: python

   import numpy as np
   from madng_tpsa import Descriptor, TpsaTensor

   d = Descriptor(('x', 'p'), order=4, param_names=('k',), param_order=2)
   x, p = d.vars()
   k = d.param('k')
   t = TpsaTensor([x + k, x*p])

   t.evaluate([1, 2], [5])                  # array([6., 2.])
   t.evaluate([[1, 2], [3, 4]], [5])        # shape (2, 2)
   t.evaluate([1, 2], [[5], [6], [7]])     # shape (3, 2)

   # Independent grids: 2 phase-space points and 3 parameter settings.
   points = np.array([[1., 2.], [3., 4.]])[:, None, :]  # (2, 1, 2)
   knobs = np.array([5., 6., 7.])[None, :, None]        # (1, 3, 1)
   values = t.evaluate(points, knobs)                 # (2, 3, 2)
   assert values.shape == (2, 3, 2)
   assert np.allclose(values[1, 2], [10., 12.])

Tensor views are evaluated in logical component order, including transposed
or negatively strided views. Empty batches return empty arrays with the
corresponding shape. Complex inputs with nonzero imaginary parts temporarily
promote real TPSAs or tensors, issuing a ``UserWarning``; use ``to_complex()``
for tensors (or ``ComplexTpsa.from_tpsa()`` for scalars) to request this
explicitly. Real TPSAs evaluated at real-valued points return real results.
Neither the original coefficients nor the underlying tensor storage changes.

Evaluation uses only the stored Taylor polynomial, not the underlying function
from which it was derived. It does not impose a validity radius or estimate
truncation error. For symbolic results use ``substitute()`` instead.

.. _composition-order:

Truncation order in composition and substitution
------------------------------------------------

The descriptor's ``order`` is the maximum total order available in the
algebra. An individual TPSA's ``truncation_order`` is its active allocation
order, and its ``degree`` is the highest order with a nonzero coefficient.
These are distinct: a polynomial with degree two may still be allocated at
order six. For tensors use ``truncation_orders`` to inspect the individual
components; ``truncation_order`` requires a common allocation order.

By default, ``compose()``, ``substitute()``, ``change_basis()`` and scalar
``TpsaMap.pullback()`` retain each outer TPSA's active truncation order.
The ``<<`` and ``>>`` operators use this same default. Pass the keyword-only
``full_order=True`` to compute up to the common descriptor's order instead.
The descriptor itself is not reduced when an output is truncated. Inner
substitution polynomials are treated as stored polynomials: their active
orders do not impose an additional cap on the output. This allows an exact
first-order identity to be used without reducing the order of the outer TPSA.

.. code-block:: python

   from madng_tpsa import Descriptor, TpsaMap, TpsaTensor

   d = Descriptor(('x',), order=6)
   x = d.var('x')
   f = (x**2).truncate(2)
   g = TpsaMap([x + x**2])
   t = TpsaTensor([f, (x**2).truncate(4)])

   a = g.pullback(f)                     # x**2, order 2
   b = g.pullback(f, full_order=True)    # x**2 + 2*x**3 + x**4, order 6
   assert a.truncation_order == 2
   assert b.truncation_order == 6
   assert (f << g) == a
   assert t.compose(g).flat[0] == a
   assert t.substitute(x=x+x**2, full_order=True).flat[0] == b

This distinguishes re-expressing a truncated Taylor jet from composing a
known exact polynomial. If only the second-order jet of a function is known,
new third- and fourth-order terms from composition are not in general the
true Taylor coefficients of that function. ``full_order=True`` cannot
recover omitted terms; it only computes higher-order contributions of the
stored polynomial. Conversely, if the polynomial is known to be exact,
these contributions can be useful.

.. warning::

   Even with the default order preservation, unknown terms of a truncated
   outer polynomial may contribute to lower orders when the substitution
   has a nonzero constant part. An inner polynomial that is itself an
   incomplete Taylor jet can also limit the accuracy of the composition.
   The library does not infer mathematical error bounds or validity orders
   from either polynomial. Descriptor parameter and individual exponent
   caps may cause additional truncation.

Polynomial substitution
-----------------------

``substitute(var_subs=None, param_subs=None, /, *, full_order=False,
**substitutions)`` simultaneously replaces descriptor variables and parameters
in every tensor component. It returns a new tensor with the original shape
and concrete built-in container type. See :ref:`composition-order` for the
order policy.

The first two arguments are positional-only and refer to the input variables
and parameters, respectively, not to the tensor's output components. Each
argument accepts:

* ``None``: leave that entire group unchanged.
* A scalar or a single real or complex TPSA: broadcast to every input in the
  group. Scalars represent constant polynomials, not offsets.
* A sequence or one-dimensional NumPy array: one scalar or TPSA per input,
  in the original descriptor's ``var_names`` or ``param_names`` order.
  The length must equal ``d.num_vars`` or ``d.num_params``, respectively.

.. code-block:: python

   import numpy as np

   variables_zero = tensor.substitute(0.)      # Keep parameter dependence
   nominal = tensor.substitute(None, 0.)       # Keep variable dependence
   fixed = tensor.substitute(0., 1.)           # Fix both groups
   constants = tensor.substitute(0., 0.)       # Constant TPSAs, not an array
   rescaled = tensor.substitute([2*q, p])      # Substitute all variables
   shifted = tensor.substitute(None, [k+0.1])  # Substitute all parameters
   broadcast = tensor.substitute(q)            # Both input variables become q
   array_input = tensor.substitute(np.zeros(d.num_vars))

Alternatively, use keyword arguments to replace individual named variables
or parameters. All unspecified inputs retain their identity substitutions.

.. code-block:: python

   nominal = tensor.substitute(k=0)
   shifted = tensor.substitute(k=k+0.1)
   rescaled = tensor.substitute(q=2*q, k=0.5)
   swapped = tensor.substitute(q=p, p=q)

Substitutions are simultaneous, not sequential: both ``tensor.substitute(p=q,
q=p)`` and ``tensor.substitute([p, q])`` exchange the two input coordinates.
Non-``None`` positional groups cannot be combined with named substitutions
(``TypeError``). Incorrect group lengths or array dimensions raise
``ValueError``. The positional-only group arguments leave labels such as
``var_subs`` and ``param_subs`` available for named substitution. The keyword
``full_order`` is reserved for the order policy; use positional substitution
if a descriptor coordinate itself has that name.

Substitution TPSAs must have the same set of variable labels as the original
descriptor; different label ordering is supported. Compatible descriptors are
unified, including additional parameters introduced by substitutions, and
complex substitutions promote real tensors to complex tensors. Unknown
substitution names raise ``KeyError``.

Unlike ``evaluate()``, this operation returns symbolic TPSA polynomials.
Unlike ``compose()``, it allows explicit substitution of parameters.
Setting a parameter to zero removes its polynomial dependence, but does not
remove the parameter from the descriptor. Use ``change_descriptor()`` to
remove parameters that are no longer needed.

All results remain subject to the common descriptor's truncation limits.
Calling ``substitute()`` or ``substitute(None, None)`` returns an independent
copy by default; ``full_order=True`` expands the allocations to descriptor
order without adding any previously missing coefficients. Broadcasting over
an empty group (for example, a descriptor without parameters) is a no-op.
An empty sequence is valid only for an empty group.

.. _coordinate-basis:

Changing coordinates and parameters
-----------------------------------

``change_basis(transformations, *, names=None, full_order=False)`` expresses
an existing polynomial in new coordinates. Unlike ordinary substitution, it
constructs a descriptor with the new coordinate labels. Each mapping key is
an old variable or parameter name, and its callable describes that old
coordinate **as a function of the new coordinates**, not the reverse.

For example, to express a polynomial in ``x = u + u**2``:

.. code-block:: python

   from madng_tpsa import Descriptor

   d = Descriptor(('x',), order=4)
   x = d.var('x')
   f = x**2
   transformed = f.change_basis({'x': lambda u: u + u**2})
   assert transformed.descriptor.var_names == ('u',)
   print(transformed.format())  # u² + 2·u³ + u⁴

The callable's argument names are inspected before it is evaluated, so the
new variable ``u`` need not be defined in the caller's scope. Named functions
and lambdas both work. Arguments whose names correspond to unchanged
coordinates receive their identity TPSAs. An optional argument whose name
is not a new coordinate keeps its Python default value. Variadic callables
(``*args`` or ``**kwargs``) are not supported.

For a coupled transformation, the association between old and new slots may
be ambiguous. Supply ``names`` explicitly in that case:

.. code-block:: python

   d = Descriptor(('x', 'y'), order=4)
   x, y = d.vars()
   f = x**2 + 3*x*y + y**2
   transformed = f.change_basis(
       {'x': lambda u, v: u + v, 'y': lambda u, v: u - v},
       names={'x': 'u', 'y': 'v'},
   )
   u, v = transformed.descriptor.vars()
   assert transformed.is_close(5*u**2 - v**2)

Untransformed slots retain their labels and act as identities. New labels
must be unique. For each transformed slot, if exactly one required callable
argument is not an unchanged coordinate, its name is inferred automatically;
otherwise the corresponding entry in ``names`` is required. Each slot
retains its position, variable/parameter status and individual exponent cap.
The number of variables and parameters and the descriptor's total and
parameter order limits are unchanged. Mixing coordinates with different caps
can therefore discard terms under the inherited truncation rules.

Callables receive independently allocated, full-order real TPSAs. They may
return numerical scalars or real/complex TPSAs on the new descriptor. Complex
results promote the entire tensor to complex storage. The transformations
are simultaneous; one callback's result is not fed into another. The active
output order follows :ref:`composition-order`.

Scalar TPSAs, tensors, vectors, vector fields and maps all support this API.
The result has independent coefficient allocations for every logical slot,
including repeated references and non-contiguous views; the original
coefficients and storage are not changed. Equivalent descriptors may be
interned. An empty transformation is a copy by default and expands
allocations when ``full_order=True``.

.. important::

   ``change_basis()`` substitutes **inputs only**. For a map ``M`` and a
   coordinate transformation ``X`` from new to old coordinates, the operation
   computes ``M`` composed with ``X`` (with the new descriptor labels), not
   the conjugated map ``X^{-1} << M << X``. Vector components likewise are
   not transformed by the Jacobian of the coordinate change. Neither
   invertibility nor symplecticity is checked. A complex coordinate change
   does not automatically change the Poisson pair factors; see
   :doc:`tpsa_vector_field`.

For a nonlinear momentum reparametrisation and heterogeneous tensor orders,
see ``examples/08_coordinate_changes.py``.


Strided views and tensor contractions
-------------------------------------

Basic slicing, negative steps, ``None``, ellipsis, ``transpose()``,
``swapaxes()`` and ``.T`` produce shared-storage views without copying TPSAs.
Integer-list/array indexing and Boolean array masks produce independent
storage with shared scalar references; see :ref:`tpsa-ownership`.
The ``flat`` property enumerates a view in logical row-major order, even
when its backing storage is noncontiguous. Native kernels receive a packed
pointer array for noncontiguous views. Cache entries are invalidated when
components are replaced. ``x in tensor`` tests *object identity*, not
polynomial equality.

Use ``@`` for rank-one/rank-two matrix multiplication, ``inner()`` for
last-axis contraction, ``trace()`` for a diagonal sum, ``tensordot()`` to
select paired axes and ``einsum('ij,jk->ik', A, B)`` for explicit-index
contractions. ``einsum`` accepts only explicit ASCII single-letter subscripts
(no ellipsis or batched broadcasting in this implementation).
A complete contraction returns a scalar TPSA instead of a rank-zero tensor.

API reference
-------------

.. autoclass:: madng_tpsa.tensor.TpsaTensor
   :members:
   :inherited-members:
   :special-members: __getitem__, __setitem__, __len__, __iter__, __contains__, __neg__, __add__, __sub__, __mul__, __truediv__, __matmul__, __lshift__, __rrshift__
