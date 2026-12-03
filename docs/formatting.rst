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
