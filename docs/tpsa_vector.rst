TpsaVector
==========

.. automodule:: madng_tpsa.vector

Ownership and mutation
----------------------

Vectors, maps and vector fields share :ref:`tpsa-ownership`. Construction
copies external components unless ``copy=False``. Named and numeric access
return the stored scalar; all assignments modify its polynomial in place.
For component names use either ``v.q`` or ``v['q']``. Basic views share
allocations, advanced indexing copies values, and ``select`` allows explicit
sharing. Bulk coefficients and writable linear coefficient arrays are
inherited from :class:`~madng_tpsa.tensor.TpsaTensor`.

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
