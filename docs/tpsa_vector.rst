TpsaVector
==========

.. automodule:: madng_tpsa.vector

Ownership and mutation
----------------------

Vectors, maps and vector fields share the :ref:`tpsa-ownership` rules.
Construction and ordinary assignment retain mutable TPSA references.
``components``, ``named_components`` and named attributes expose those
scalars directly; the tuple or mapping being read-only is not a guarantee
of coefficient independence. The mapping is a snapshot, not a live view
of slots.

Prefer vector-level ``set_coefficient()`` and ``const_part`` assignment when
changing a vector: these copy the affected polynomials before replacing
slots, leaving external scalar aliases unchanged. A basic tensor slice
shares the vector's slots, while an advanced slice has independent slots.
Use ``copy()`` for independent polynomials, including when you intend to
modify a scalar obtained by indexing or by name.

Polynomial substitution
-----------------------

:meth:`~madng_tpsa.vector.TpsaVector.substitute` substitutes input variables
and parameters in every vector component while preserving the vector type.
For a vector ``v``, use ``v.substitute(0.)`` to set all variables to zero,
``v.substitute(None, 0.)`` to set all parameters to zero, or named arguments
for individual inputs. See :doc:`tpsa_tensor` for the full substitution API.

API reference
-------------

.. autoclass:: madng_tpsa.vector.TpsaVector
   :members:
   :inherited-members:
