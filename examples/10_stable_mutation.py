"""Independent construction, shared selections, and batched linear updates."""

import numpy as np

from madng_tpsa import Descriptor, TpsaMap

d = Descriptor(var_names=('x', 'px'), param_names=('k',), order=4)
x, px = d.vars()
m = TpsaMap([x, px])
old = m.x
m.x += 1
m['px'] = px + x**2
assert m.x is old and x.const_part == 0
m.linear_coefficients = np.eye(2)
m.linear_param_coefficients = [[0.1], [0.2]]
indices = d.monomial_index([(2, 0, 0), (0, 2, 0)])
m.set_coefficients_by_index(indices, [[1, 2], [3, 4]])
print(m.get_coefficients_by_index(indices))
snapshot = m[['x', 'px']]
m.select(['x']).const_part = 3
assert snapshot[0].const_part == 1
assert old.const_part == 3
