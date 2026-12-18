"""Callable basis changes, active composition orders, and formatting."""

from __future__ import annotations

import numpy as np

from madng_tpsa import ComplexTpsa, Descriptor, TpsaMap, TpsaTensor, compose

# A TPSA can be allocated at lower order than its descriptor supports.
d = Descriptor(('x',), order=6)
x = d.var('x')
f = (x**2).truncate(2)
g = TpsaMap([x + x**2])

# The callable defines the OLD coordinate as a function of the NEW one.
# The name u is inferred before the lambda is evaluated.
a = f.change_basis({'x': lambda u: u + u**2})
b = f.change_basis({'x': lambda u: u + u**2}, full_order=True)
u = b.descriptor.var('u')
assert a.truncation_order == 2
assert b.truncation_order == 6
assert a.is_close(u**2)
assert b.is_close(u**2 + 2 * u**3 + u**4)
print('Taylor jet:', a.format())
print('Exact polynomial composition:', b.format())

# Composition defaults to full descriptor order; substitution and basis
# changes retain active order by default. The mixed-order composition
# calls intentionally issue warnings, under either order policy.
t = TpsaTensor([f, (x**2).truncate(4)])
composed = compose(t, g, full_order=False)
substituted = t.substitute(x=x + x**2)
assert tuple(c.truncation_order for c in composed.flat) == (2, 4)
assert composed.is_close(substituted)
full = compose(f, g)
assert (f**g).is_close(full)
assert full.is_close(x**2 + 2 * x**3 + x**4)
assert all(c.truncation_order == 6 for c in compose(t, g).flat)

# A basis change preserves each logical component's order and owns new memory.
view = TpsaTensor([[f, x], [x, f]]).T
changed = view.change_basis({'x': lambda u: u + u**2})
assert changed.shape == view.shape
assert tuple(c.truncation_order for c in changed.flat) == (2, 6, 6, 2)
changed.flat[0].const_part = 5.0
assert f.const_part == 0.0
assert changed.flat[3].const_part == 0.0

# Multiple coordinates can depend on one another simultaneously. Use names
# to specify which old slot supplies each new coordinate's order limits.
d = Descriptor(('q', 'p'), order=5)
q, p = d.vars()
f = q**2 + p**2
rotated = f.change_basis(
    {'q': lambda u, v: (u + v) / np.sqrt(2), 'p': lambda u, v: (v - u) / np.sqrt(2)},
    names={'q': 'u', 'p': 'v'},
)
u, v = rotated.descriptor.vars()
assert rotated.is_close(u**2 + v**2)

# Real-to-complex promotion: h+ = q + i*p, h- = q - i*p.
# The inverse relations express q and p in the new phasors.
phasor = f.change_basis(
    {
        'q': lambda hx_plus, hx_minus: (hx_plus + hx_minus) / 2,
        'p': lambda hx_plus, hx_minus: (hx_plus - hx_minus) / (2j),
    },
    names={'q': 'hx_plus', 'p': 'hx_minus'},
)
hp, hm = phasor.descriptor.vars()
assert isinstance(phasor, ComplexTpsa)
assert phasor.is_close(ComplexTpsa.from_tpsa(hp * hm))
print('Phasor representation:', phasor.format())

# A realistic use of a parameter basis change: pzeta -> delta for a tune jet.
# The numbers are illustrative; no accelerator model is needed for this script.
d = Descriptor(('x',), order=6, param_names=('pzeta',), param_order=6)
pzeta = d.zero()
pzeta.set((0, 1), 1.0)  # Full-order identity for a descriptor parameter.
qx = d.constant(62.31) + 9.7 * pzeta + 150 * pzeta**2 - 2.4e4 * pzeta**3
qx = qx.truncate(5)
beta0 = 0.8


def pzeta_from_delta(delta):
    """Return canonical momentum in terms of relative momentum deviation."""
    u = delta * (2 + delta)
    return u / (1 + np.sqrt(1 + beta0**2 * u))


qx_delta = qx.change_basis({'pzeta': pzeta_from_delta})
assert qx_delta.descriptor.param_names == ('delta',)
assert qx_delta.truncation_order == qx.truncation_order == 5
assert qx.descriptor.param_names == ('pzeta',)
print('Tune in canonical momentum:', qx.format(coeff_spec='.8g'))
print('Tune in relative momentum:', qx_delta.format(coeff_spec='.8g'))

# Formatting changes labels and coefficient precision for display only.
d = Descriptor(('Jx', 'pkin', 'pzeta'), order=3)
jx, pkin, pzeta = d.vars()
f = 1.23456789 * jx + pkin * pzeta
print(f.format(coeff_spec='.8g', force_momenta=('pkin',)))
print(f.format('math', force_momenta=('pkin',)))
print(f.format('code', coeff_spec='.6g'))
