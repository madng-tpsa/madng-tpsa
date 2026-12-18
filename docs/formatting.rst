Formatting
==========

:func:`~madng_tpsa.formatting.format_polynomial` formats real and complex TPSA
coefficients as Unicode, code-like expressions, IPython mathematics, or Rich
tables. Unicode expressions render genuinely complex coefficients as, for
example, ``(2+3j)·q²``. The optional ``max_terms`` controls truncation of the
displayed terms (``None`` means no limit; ``0`` hides all terms).

Tensor formatting preserves the logical shape for text output. Named vectors,
vector fields and maps retain coordinate-labelled equations. The optional
``max_tpsa`` limits the displayed components in C-order; omitted components
and polynomial terms are indicated by ellipses.

Use ordinary ``print`` for Unicode, code, and coefficient tables,
and a compatible notebook frontend for mathematics::

    from IPython.display import display

    print(tensor.format(style='unicode'))
    print(tensor.format(style='code'))
    print(tensor.format(style='table'))
    display(tensor.format(style='math'))

Tables include output-coordinate or tensor-index columns. Math output uses
column vectors, matrices, or labelled matrix slices for higher ranks.
Math formatting returns a :class:`~madng_tpsa.formatting.LatexExpression`,
a string containing raw LaTeX that also implements the rich-display protocol.
It does not require IPython. A compatible frontend such as Jupyter renders
the expression; in a terminal, use ``print(tensor.format(style='math'))``
to inspect the raw LaTeX (also accessible through the ``data`` property).

Coefficient precision
---------------------

The keyword ``coeff_spec`` accepts a Python floating-point format specifier,
for example ``'.5g'`` for five significant digits, ``'.4f'`` for four decimal
places, or ``'.8e'`` for scientific notation. It can be passed to scalar and
tensor ``format()`` methods and ``format_polynomial()``. By default the
formatter chooses its usual style-specific representation.

.. code-block:: python

   from madng_tpsa import Descriptor

   d = Descriptor(('x',), order=4)
   x = d.var('x')
   f = 1.23456789 + 12345.6789*x**2
   print(f.format(coeff_spec='.8g'))
   print(f.format('table', coeff_spec='.4e'))
   print(f.format('code', coeff_spec='.6g'))

This controls display only: the native coefficients are not rounded or
changed. The separate ``tol`` and ``max_terms`` options determine which
terms are shown, not the precision with which they are displayed.

Action and momentum notation
----------------------------

Labels ``Jx``, ``Jy`` and ``Js`` are displayed as actions with subscripts.
The usual momentum labels (for example ``px`` and ``pzeta``) are also
recognised. For additional momentum-like names, supply ``force_momenta``
as a tuple of full descriptor labels. The first character becomes the base
symbol and the remainder is formatted as a subscript.

.. code-block:: python

   d = Descriptor(('Jx', 'pkin', 'pzeta'), order=3)
   jx, pkin, pzeta = d.vars()
   f = jx + pkin*pzeta
   print(f.format(force_momenta=('pkin',)))
   print(f.format('math', force_momenta=('pkin',)))
   print(f.format('code'))  # literal labels Jx, pkin, pzeta

``force_momenta`` applies to Unicode, LaTeX and coefficient-table labels.
Do not pass it with ``style='code'`` (a warning is issued). Forced momentum
names must contain at least two characters. All names remain unchanged in
the descriptor.

Phasor coordinates
------------------

The Python-compatible labels ``hx_plus``, ``hx_minus``, ``hy_plus``,
``hy_minus``, ``hs_plus`` and ``hs_minus`` are displayed as signed phasors
in Unicode, mathematics and coefficient tables. For example, ``hx_plus``
is shown as ``hₓ⁺`` or :math:`h_x^+`. Powers are parenthesised to distinguish
the exponent from the phasor sign: ``(hₓ⁺)²`` or :math:`(h_x^+)^2`.
Code-like formatting retains the literal Python identifiers.

.. code-block:: python

    from madng_tpsa import Descriptor

    d = Descriptor(var_names=('hx_plus', 'hx_minus'), order=3)
    hp, hm = d.vars()
    print((hp**2 * hm).format())  # (hₓ⁺)²·hₓ⁻

This is a display convention only; it does not change the descriptor,
Poisson tensor or polynomial coefficients.

.. autodata:: madng_tpsa.formatting.FormatStyle

.. autofunction:: madng_tpsa.formatting.format_polynomial

.. autofunction:: madng_tpsa.formatting.format_coeff

.. autofunction:: madng_tpsa.formatting.format_coord

.. autofunction:: madng_tpsa.formatting.to_superscript

.. autofunction:: madng_tpsa.formatting.to_subscript
