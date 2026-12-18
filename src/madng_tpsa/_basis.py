"""Callable coordinate substitutions on renamed TPSA descriptors."""

from __future__ import annotations

from inspect import Parameter, signature
from typing import TYPE_CHECKING, SupportsComplex, SupportsFloat

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ._typing import BasisTransformation, Scalar, TpsaSeries
    from .tensor import TpsaTensor

from .complex_tpsa import ComplexTpsa
from .descriptor import Descriptor
from .tpsa import Tpsa


def _identity(descriptor: Descriptor, name: str) -> Tpsa:
    """Allocate a full-order identity, including for a descriptor parameter."""
    coordinate = descriptor.zero(order=descriptor.order)
    monomial = [0] * descriptor.monomial_length
    monomial[(descriptor.var_names + descriptor.param_names).index(name)] = 1
    coordinate.set(monomial, 1.0)
    return coordinate


def change_basis(
    tensor: TpsaTensor,
    transformations: Mapping[str, BasisTransformation],
    *,
    names: Mapping[str, str] | None = None,
    full_order: bool = False,
) -> TpsaTensor[Tpsa] | TpsaTensor[ComplexTpsa]:
    """Rename coordinate slots and compose all components in the new algebra."""
    old = tensor.descriptor
    old_names = old.var_names + old.param_names
    rename = dict(names or {})
    unknown = transformations.keys() - set(old_names)
    if unknown:
        err_mess = f'Unknown source coordinates: {sorted(unknown)}'
        raise KeyError(err_mess)
    unknown = rename.keys() - transformations.keys()
    if unknown:
        err_mess = f'Names supplied for untransformed coordinates: {sorted(unknown)}'
        raise ValueError(err_mess)
    if not transformations:
        return tensor._substitute_named({}, full_order=full_order)

    unchanged = set(old_names) - transformations.keys()
    arguments = {}
    for name, func in transformations.items():
        params = tuple(signature(func).parameters.values())
        if any(p.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD) for p in params):
            err_mess = f'Variadic transformation for {name!r} is not supported'
            raise TypeError(err_mess)
        arguments[name] = params
        if name not in rename:
            candidates = [
                p.name for p in params if p.default is Parameter.empty and p.name not in unchanged
            ]
            if len(candidates) != 1:
                err_mess = f'Cannot infer new name for {name!r}; supply names explicitly'
                raise ValueError(err_mess)
            rename[name] = candidates[0]

    new_names = tuple(rename.get(name, name) for name in old_names)
    if any(not isinstance(name, str) or not name for name in new_names):
        err_mess = 'New coordinate names must be nonempty strings'
        raise ValueError(err_mess)
    if len(set(new_names)) != len(new_names):
        err_mess = 'New coordinate names must be unique'
        raise ValueError(err_mess)

    # Validate required arguments before invoking any user callable.
    available = set(new_names)
    for name, params in arguments.items():
        missing = {p.name for p in params if p.default is Parameter.empty} - available
        if missing:
            err_mess = f'Unknown arguments for transformation {name!r}: {sorted(missing)}'
            raise ValueError(err_mess)

    var_map = {name: rename[name] for name in old.var_names if name in rename}
    param_map = {name: rename[name] for name in old.param_names if name in rename}
    new = Descriptor(
        var_names=new_names[: old.num_vars],
        order=old.order,
        param_names=new_names[old.num_vars :],
        param_order=old.param_order,
        max_orders=old.max_orders,
    )

    substitutions: dict[str, Scalar | TpsaSeries] = {}
    for name, func in transformations.items():
        args = []
        kwargs = {}
        for p in arguments[name]:
            # Each invocation receives fresh coordinates, even if a callback
            # mutates its arguments in place. Defaults may hold scalar settings.
            if p.name in available:
                value = _identity(new, p.name)
            elif p.kind == Parameter.POSITIONAL_ONLY:
                value = p.default
            else:
                continue
            if p.kind == Parameter.POSITIONAL_ONLY:
                args.append(value)
            else:
                kwargs[p.name] = value
        result = func(*args, **kwargs)
        if isinstance(result, (Tpsa, ComplexTpsa)):
            if result.descriptor is not new:
                err_mess = f'Transformation {name!r} must return a TPSA on the new descriptor'
                raise ValueError(err_mess)
        elif not isinstance(result, (SupportsFloat, SupportsComplex)):
            err_mess = f'Transformation {name!r} must return a scalar or TPSA'
            raise TypeError(err_mess)
        substitutions[rename[name]] = result

    # Both conversion and composition allocate independently for every logical
    # slot. In particular, neither operation writes through views or aliases.
    converted = tensor.change_descriptor(new, var_name_map=var_map, param_name_map=param_map)
    return converted._substitute_named(substitutions, full_order=full_order)
