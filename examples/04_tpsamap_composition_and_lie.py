"""Composition, inversion, parameters, and Lie-map operations."""

from madng_tpsa import (
    Descriptor,
    TpsaMap,
    TpsaVectorField,
    compose,
    hamiltonian_flow,
    lie_exp,
    lie_log_generator,
)

descriptor = Descriptor(
    var_names=['q', 'p'],
    order=5,
    param_names=['k'],
    param_order=2,
)

q, p = descriptor.vars()
k = descriptor.param('k')

kick = TpsaMap(
    q=q,
    p=p - k * q**2,
)

drift = TpsaMap(
    q=q + p,
    p=p,
)

print('Kick:')
print(kick)
print()
# TpsaMap(q = q, p = p - q²·k)

print('Drift:')
print(drift)
print()
# TpsaMap(q = q + p, p = p)

# Composition convention: compose(left, right) == left(right(z)).
one_step = compose(drift, kick)
# Experimental syntax; prefer compose() in production code.
assert (drift**kick).is_close(one_step)
# Lie exponentiation returns a concrete map, with no deferred proxy.
flow = lie_exp(q**2 / 2)
assert compose(flow, lie_exp(-(q**2) / 2)).is_close(TpsaMap(descriptor))
assert hamiltonian_flow(q**2 / 2, 0.3).is_close(lie_exp(-0.3 * (q**2) / 2))

print('Drift after kick:')
print(one_step)
print()
# TpsaMap(q = q + p - q²·k, p = p - q²·k)

print('Evaluate for q=0.1, p=0.02, k=0.5:')
print(one_step.evaluate([0.1, 0.02], param_values=[0.5]))
print()
# [0.115 0.015]

# Unlike evaluate(), substitute() returns a symbolic map.
# Unspecified variables and parameters are left unchanged.
nominal = one_step.substitute(k=0)
print('Nominal map (k=0):')
print(nominal)
print()
assert nominal.components == drift.components

fixed_strength = one_step.substitute(k=0.5)
print('Map at fixed strength (k=0.5):')
print(fixed_strength)
print()
assert fixed_strength.q == q + p - 0.5 * q**2
assert fixed_strength.p == p - 0.5 * q**2

shifted_strength = one_step.substitute(k=k + 0.5)
assert shifted_strength.q == q + p - (k + 0.5) * q**2
assert shifted_strength.p == p - (k + 0.5) * q**2

# Substitute coordinates and parameters simultaneously.
rescaled = one_step.substitute(q=2 * q, k=0.5)
assert rescaled.q == 2 * q + p - 2 * q**2
assert rescaled.p == p - 2 * q**2

# Set all parameters to zero, keeping the original descriptor.
nominal = one_step.substitute(None, 0.0)
assert nominal.components == drift.components
assert nominal.descriptor is descriptor

# Positional substitutions act on the input coordinates and/or parameters.
# A scalar broadcasts; None retains the corresponding group's identities.
assert one_step.substitute(0.0).components == (descriptor.zero(), descriptor.zero())
assert one_step.substitute(0.0, 1.0).components == (descriptor.zero(), descriptor.zero())
assert one_step.substitute([2 * q, p], 0.5).components == rescaled.components
assert one_step.substitute(None, [k + 0.5]).components == shifted_strength.components
assert one_step.substitute([p, q]).components == one_step.substitute(q=p, p=q).components

# A single polynomial can also be broadcast to all variables.
assert one_step.substitute(q).components == one_step.substitute(q=q, p=q).components

print('Formal inverse:')
inverse = one_step.inverse()
print(inverse)
print()
# TpsaMap(q = q - p, p = p + q²·k - 2·q·p·k + ...)

print('Compose map with its inverse:')
identity_check = compose(one_step, inverse)
print(identity_check)
print()
# TpsaMap(q = q, p = p)

generator = k * q**3 / 3

print('Scalar Lie generator:')
print('f =', generator.format(style='code'))
print()
# f = 0.333333 * q**3 * k

field = TpsaVectorField.from_generator(generator)
print('MAD-NG Hamiltonian vector field G = -S grad(f):')
print('G_q =', field[0].format(style='code'))
print('G_p =', field[1].format(style='code'))
print()
# G_q = 0
# G_p = q**2 * k

print('Convert field back to scalar generator:')
print(field.to_generator().format(style='code'))
print()
# 0.333333 * q**3 * k

identity = TpsaMap(descriptor)
# MAD-NG convention: lie_exp(generator) == exp(:generator:) identity.
lie_map = lie_exp(generator)
assert lie_exp(field).is_close(lie_map)
assert lie_exp(generator, identity).is_close(lie_map)

print('Lie map exp(:f:) applied to the identity:')
print(lie_map)
print()
# TpsaMap(q = q, p = p + q²·k)

assert lie_map.q == q
assert lie_map.p == p + k * q**2

print('Recover the logarithmic generator:')
print(lie_log_generator(lie_map).format(style='code'))
# 0.333333 * q**3 * k
