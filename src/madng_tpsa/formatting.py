"""Formatting helpers for TPSA polynomials.

The public :data:`FormatStyle` alias selects code-like, mathematical, or table
output. :func:`format_polynomial` is used by the TPSA objects' ``format``
methods.
"""

from __future__ import annotations

from itertools import product
from math import prod
from typing import TYPE_CHECKING, Literal, TypeAlias, overload
from warnings import warn

from rich.console import Console
from rich.table import Table

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Any, SupportsFloat

    from ._tpsa_base import _TpsaBase

FormatStyle = Literal['unicode', 'code', 'math', 'table']
FormatStringStyle = Literal['unicode', 'code']
_Coefficients: TypeAlias = dict[tuple[int, ...], float | complex]


# ===========================
# === Custum Output Types ===
# ===========================


class LatexExpression(str):
    """LaTeX source with a rich-display hook, independent of IPython.

    Printing the expression returns raw LaTeX. Compatible notebook frontends
    render it as mathematics via the standard ``_repr_latex_`` protocol.
    """

    @property
    def data(self) -> str:
        """Return the raw LaTeX source (compatible with IPython's Math object)."""
        return str(self)

    def _repr_latex_(self) -> str:
        """Return display mathematics for compatible rich-display frontends."""
        return r'$\displaystyle ' + self + '$'


class PrintableTable(Table):
    """Rich table supporting Python's built-in print()."""

    def __str__(self) -> str:
        console = Console(color_system=None)
        with console.capture() as capture:
            console.print(self)
        return capture.get().rstrip('\n')


# ======================
# === Character Maps ===
# ======================

# q is missing
_SUPERSCRIPT_MAP = str.maketrans(
    {
        '0': '⁰',
        '1': '¹',
        '2': '²',
        '3': '³',
        '4': '⁴',
        '5': '⁵',
        '6': '⁶',
        '7': '⁷',
        '8': '⁸',
        '9': '⁹',
        '+': '⁺',
        '-': '⁻',
        '=': '⁼',
        '(': '⁽',
        ')': '⁾',
        'a': 'ᵃ',
        'b': 'ᵇ',
        'c': 'ᶜ',
        'd': 'ᵈ',
        'e': 'ᵉ',
        'f': 'ᶠ',
        'g': 'ᵍ',
        'h': 'ʰ',
        'i': 'ⁱ',
        'j': 'ʲ',
        'k': 'ᵏ',
        'l': 'ˡ',
        'm': 'ᵐ',
        'n': 'ⁿ',
        'o': 'ᵒ',
        'p': 'ᵖ',
        'r': 'ʳ',
        's': 'ˢ',
        't': 'ᵗ',
        'u': 'ᵘ',
        'v': 'ᵛ',
        'w': 'ʷ',
        'x': 'ˣ',
        'y': 'ʸ',
        'z': 'ᶻ',
    }
)

# b,c,d,f,g,q,r,u,v,w are missing
_SUBSCRIPT_MAP = str.maketrans(
    {
        '0': '₀',
        '1': '₁',
        '2': '₂',
        '3': '₃',
        '4': '₄',
        '5': '₅',
        '6': '₆',
        '7': '₇',
        '8': '₈',
        '9': '₉',
        '+': '₊',
        '-': '₋',
        '=': '₌',
        '(': '₍',
        ')': '₎',
        'a': 'ₐ',
        'e': 'ₑ',
        'h': 'ₕ',
        'i': 'ᵢ',
        'j': 'ⱼ',
        'k': 'ₖ',
        'l': 'ₗ',
        'm': 'ₘ',
        'n': 'ₙ',
        'o': 'ₒ',
        'p': 'ₚ',
        's': 'ₛ',
        't': 'ₜ',
        'x': 'ₓ',
        'y': 'ᵧ',
        'z': '𝓏',
    }
)

_GREEK_MAP = {
    'Alpha': 'Α',
    'alpha': 'α',
    'Beta': 'Β',
    'beta': 'β',
    'Gamma': 'Γ',
    'gamma': 'γ',
    'Delta': 'Δ',
    'delta': 'δ',
    'Epsilon': 'Ε',
    'epsilon': 'ε',
    'varepsilon': 'ϵ',  # Note that LaTeX uses \epsilon for varepsilon and vice-versa
    'Zeta': 'Ζ',
    'zeta': 'ζ',
    'Eta': 'Η',
    'eta': 'η',
    'Theta': 'Θ',
    'theta': 'θ',
    'Iota': 'Ι',
    'iota': 'ι',
    'Kappa': 'Κ',
    'kappa': 'κ',
    'Lambda': 'Λ',
    'lambda': 'λ',
    'Mu': 'Μ',
    'mu': 'μ',
    'Nu': 'Ν',
    'nu': 'ν',
    'Xi': 'Ξ',
    'xi': 'ξ',
    'Omicron': 'Ο',
    'omicron': 'ο',
    'Pi': 'Π',
    'pi': 'π',
    'Rho': 'Ρ',
    'rho': 'ρ',
    'Sigma': 'Σ',
    'sigma': 'σ',
    'varsigma': 'ς',
    'Tau': 'Τ',
    'tau': 'τ',
    'Upsilon': 'Υ',
    'upsilon': 'υ',
    'Phi': 'Φ',
    'phi': 'φ',
    'Chi': 'Χ',
    'chi': 'χ',
    'Psi': 'Ψ',
    'psi': 'ψ',
    'Omega': 'Ω',
    'omega': 'ω',
}


def to_superscript(s: str | int) -> str:
    """Move all characters in a string to superscript, if possible (keep basescript otherwise)."""
    if isinstance(s, int):
        s = str(s)
    return s.translate(_SUPERSCRIPT_MAP)


def to_subscript(s: str | int) -> str:
    """Move all characters in a string to subscript, if possible (keep basescript otherwise)."""
    if isinstance(s, int):
        s = str(s)
    return s.translate(_SUBSCRIPT_MAP)


# ==============================
# === Formatting Polynomials ===
# ==============================


def format_coeff(coef: SupportsFloat, coeff_spec: str | None = None) -> str:
    """Format a coefficient with explicit exponential notation."""
    value = float(coef)
    if coeff_spec is None:
        coeff_spec = '.3g' if 0.1 <= abs(value) < 1000.0 else '.2e'
    formatted = f'{value:{coeff_spec}}'
    parts = formatted.split('e')
    if len(parts) == 1:
        return parts[0]
    base, exponent = parts
    exponent = int(exponent)
    if exponent == 0:
        return base
    return f'{base}·10{to_superscript(str(exponent))}'


def format_coord(coord: str, force_momenta: tuple[str, ...] = ()) -> str:
    """Format Greek letters, momenta, action variables, and signed phasor coordinates."""
    cc, sub, sup = _parse_coord(coord, force_momenta)
    cc = _GREEK_MAP.get(cc, cc)
    sub = _GREEK_MAP.get(sub, sub)
    sup = _GREEK_MAP.get(sup, sup)
    return f'{cc}{to_subscript(sub)}{to_superscript(sup)}'


def _parse_coord(coord: str, force_momenta: tuple[str, ...]) -> tuple[str, str, str]:
    """Parse sub- and superscript for momenta, action variables, and signed phasor coordinates."""
    if coord in force_momenta and len(coord) == 1:
        err_mess = 'Momenta need to have length > 1.'
        raise ValueError(err_mess)
    # Action variable
    if coord in ('Jx', 'Jy', 'Js'):
        return 'J', coord[1], ''
    # Phasor variable
    base, _, suffix = coord.rpartition('_')
    if base in ('hx', 'hy', 'hs') and suffix in ('plus', 'minus'):
        return 'h', base[1], '+' if suffix == 'plus' else '-'
    # Momenta
    if coord in force_momenta:
        return coord[0], coord[1:], ''
    if (
        coord not in _GREEK_MAP
        and coord[0] == 'p'
        and len(coord) > 1
        and (len(coord) == 2 or coord[1:] in _GREEK_MAP)
    ):
        return 'p', coord[1:], ''
    return coord, '', ''


@overload
def format_polynomial(
    tpsa: _TpsaBase[Any, Any],
    *,
    labels: Sequence[str] | None = None,
    style: FormatStringStyle = 'unicode',
    max_terms: int | None = None,
    coeff_spec: str | None = None,
    force_momenta: tuple[str, ...] = (),
    tol: float | None = None,
) -> str: ...


@overload
def format_polynomial(
    tpsa: _TpsaBase[Any, Any],
    *,
    labels: Sequence[str] | None = None,
    style: Literal['table'],
    max_terms: int | None = None,
    coeff_spec: str | None = None,
    force_momenta: tuple[str, ...] = (),
    tol: float | None = None,
) -> PrintableTable: ...


@overload
def format_polynomial(
    tpsa: _TpsaBase[Any, Any],
    *,
    labels: Sequence[str] | None = None,
    style: Literal['math'],
    max_terms: int | None = None,
    coeff_spec: str | None = None,
    force_momenta: tuple[str, ...] = (),
    tol: float | None = None,
) -> LatexExpression: ...


@overload
def format_polynomial(
    tpsa: _TpsaBase[Any, Any],
    *,
    labels: Sequence[str] | None = None,
    style: FormatStyle,
    max_terms: int | None = None,
    coeff_spec: str | None = None,
    force_momenta: tuple[str, ...] = (),
    tol: float | None = None,
) -> str | PrintableTable: ...


def format_polynomial(
    tpsa: _TpsaBase[Any, Any],
    *,
    labels: Sequence[str] | None = None,
    style: FormatStyle = 'unicode',
    max_terms: int | None = None,
    coeff_spec: str | None = None,
    force_momenta: tuple[str, ...] = (),
    tol: float | None = None,
) -> str | PrintableTable:
    """Format ``tpsa`` using ``labels`` for variables and parameters."""
    _validate_limits(max_terms=max_terms)
    if labels is None:
        labels = tpsa.descriptor.var_names + tpsa.descriptor.param_names
    coeffs, truncated = _select_coefficients(tpsa, max_terms, tol)
    match style:
        case 'table':
            table = _create_table(labels, (), force_momenta)
            _add_polynomial_rows(table, coeffs, coeff_spec=coeff_spec, truncated=truncated)
            return table
        case 'math':
            return LatexExpression(
                _format_expression(
                    coeffs, labels, style, coeff_spec, force_momenta, truncated=truncated
                )
            )
        case _:
            return _format_expression(
                coeffs, labels, style, coeff_spec, force_momenta, truncated=truncated
            )


def _validate_limits(max_tpsa: int | None = None, max_terms: int | None = None) -> None:
    if max_tpsa is not None and max_tpsa < 0:
        message = 'max_tpsa must be non-negative or None'
        raise ValueError(message)
    if max_terms is not None and max_terms < 0:
        message = 'max_terms must be non-negative or None'
        raise ValueError(message)


def _select_coefficients(
    tpsa: _TpsaBase[Any, Any], max_terms: int | None, tol: float | None
) -> tuple[_Coefficients, bool]:
    coeffs = tpsa.monomial_coeffs() if tol is None else tpsa.monomial_coeffs(tol=tol)
    if max_terms is None or len(coeffs) <= max_terms:
        return coeffs, False
    return dict(list(coeffs.items())[:max_terms]), True


def _format_expression(
    coeffs: _Coefficients,
    labels: Sequence[str],
    style: FormatStyle,
    coeff_spec: str | None,
    force_momenta: tuple[str, ...],
    *,
    truncated: bool,
) -> str:
    match style:
        case 'unicode':
            expression = _format_unicode(coeffs, labels, coeff_spec, force_momenta)
        case 'code':
            if force_momenta != ():
                warn_message = "Argument 'force_momenta' is not used when style='code'."
                warn(warn_message, UserWarning, stacklevel=2)
            expression = _format_code(coeffs, labels, coeff_spec)
        case 'math':
            expression = _format_latex(coeffs, labels, coeff_spec, force_momenta)
        case _:
            message = "Style must be 'unicode', 'code', 'math', or 'table'"
            raise ValueError(message)
    if not truncated:
        return expression
    ellipsis = r'\ldots' if style == 'math' else '...'
    return f'{expression} + {ellipsis}' if coeffs else ellipsis


def _format_unicode(
    coeffs: dict[tuple[int, ...], float | complex],
    labels: Sequence[str],
    coeff_spec: str | None,
    force_momenta: tuple[str, ...],
) -> str:
    """Format a series into an expression such as ``'1.38·10⁻¹² + ζ + 2pζ - 3ζ² - 2ζpζ - pζ²'``."""
    return _format_terms(
        coeffs,
        tuple(format_coord(ll, force_momenta) for ll in labels),
        separator='·',
        format_power=lambda label, exponent: (
            f'({label}){to_superscript(exponent)}'
            if label.endswith(('⁺', '⁻'))
            else f'{label}{to_superscript(exponent)}'
        ),
        format_coeff=lambda ss: format_coeff(ss, coeff_spec=coeff_spec),
    )


def _format_code(
    coeffs: dict[tuple[int, ...], float | complex],
    labels: Sequence[str],
    coeff_spec: str | None = None,
) -> str:
    """Format a series into an expression such as ``'12 + 2 * x + 3 * x * y**2'``."""
    return _format_terms(
        coeffs,
        labels,
        separator=' * ',
        format_power=lambda label, exponent: f'{label}**{exponent}',
        format_coeff=None if coeff_spec is None else lambda ss: f'{ss:{coeff_spec}}',
    )


def _latex_greek(ss: str) -> str:
    if ss == 'epsilon':
        return '\\' + 'varepsilon'
    if ss == 'varepsilon':
        return '\\' + 'epsilon'
    if ss in _GREEK_MAP:
        return '\\' + ss
    return ss


def _format_coord_latex(coord: str, force_momenta: tuple[str, ...]) -> str:
    cc, sub, sup = _parse_coord(coord, force_momenta)
    cc = _latex_greek(cc)
    sub = _latex_greek(sub)
    sup = _latex_greek(sup)
    if sub != '' and sup != '':
        cc = rf'{cc}_{{{sub}}}^{{{sup}}}'
    elif sup != '':
        cc = rf'{cc}^{{{sup}}}'
    elif sub != '':
        cc = rf'{cc}_{{{sub}}}'
    return cc
    # if len(coord) == 1 and coord.isascii() and coord.isalpha():
    #     return escaped
    # return rf'\mathrm{{{escaped}}}'


def _format_latex_coeff(value: float, coeff_spec: str | None) -> str:
    value_str = f'{value:g}' if coeff_spec is None else f'{value:{coeff_spec}}'
    mantissa, sep, exponent = value_str.partition('e')
    return rf'{mantissa}\times 10^{{{int(exponent)}}}' if sep else mantissa


def _format_latex(
    coeffs: _Coefficients,
    labels: Sequence[str],
    coeff_spec: str | None,
    force_momenta: tuple[str, ...],
) -> str:
    return _format_terms(
        coeffs,
        tuple(_format_coord_latex(label, force_momenta) for label in labels),
        separator=' ',
        format_power=lambda label, exponent: (
            rf'({label})^{{{exponent}}}'
            if label.endswith(('^{+}', '^{-}'))
            else rf'{label}^{{{exponent}}}'
        ),
        format_coeff=lambda ss: _format_latex_coeff(ss, coeff_spec),
        imaginary_unit=r'\mathrm{i}',
    )


def _factors(
    monomial: tuple[int, ...],
    labels: Sequence[str],
    format_power: Callable[[str, int], str],
) -> list[str]:
    factors = []
    for label, exponent in zip(labels, monomial, strict=True):
        if exponent == 1:
            factors.append(label)
        elif exponent > 1:
            factors.append(format_power(label, exponent))
    return factors


def _format_terms(
    coeffs: dict[tuple[int, ...], float | complex],
    labels: Sequence[str],
    separator: str,
    format_power: Callable[[str, int], str],
    format_coeff: Callable[[float], str] | None = None,
    imaginary_unit: str = 'j',
) -> str:
    if not coeffs:
        return '0'

    chunks: list[str] = []
    for monomial, coefficient in coeffs.items():
        factors = _factors(monomial, labels, format_power)
        if isinstance(coefficient, complex):
            if coefficient.imag != 0:
                if coefficient.real == 0:
                    real = '0'
                else:
                    real = (
                        f'{coefficient.real:g}'
                        if format_coeff is None
                        else format_coeff(coefficient.real)
                    )
                imag = (
                    f'{abs(coefficient.imag):g}'
                    if format_coeff is None
                    else format_coeff(abs(coefficient.imag))
                )
                sign = '+' if coefficient.imag > 0 else '-'
                term = f'({real}{sign}{imag}{imaginary_unit})'
                if factors:
                    term += separator + separator.join(factors)
                chunks.append(term if not chunks else f' + {term}')
                continue
            coefficient = coefficient.real

        magnitude = abs(coefficient)
        if factors and magnitude == 1.0:
            term = separator.join(factors)
        else:
            magnitude_text = f'{magnitude:g}' if format_coeff is None else format_coeff(magnitude)
            if factors:
                factor_text = separator.join(factors)
                term = f'{magnitude_text}{separator}{factor_text}'
            else:
                term = magnitude_text

        if not chunks:
            chunks.append(f'-{term}' if coefficient < 0 else term)
        else:
            chunks.append(f' - {term}' if coefficient < 0 else f' + {term}')

    return ''.join(chunks)


def _format_table_label(label: str, force_momenta: tuple[str, ...]) -> str:
    # Preserve the existing literal table labels for ordinary coordinates.
    return format_coord(label, force_momenta)


def _create_table(
    labels: Sequence[str],
    prefix: Sequence[str],
    force_momenta: tuple[str, ...],
) -> PrintableTable:
    table = PrintableTable(show_header=True, title=None, header_style='bold deep_pink2')
    for label in prefix:
        table.add_column(label, justify='left', style='bold green', no_wrap=True)
    for label in labels:
        table.add_column(_format_table_label(label, force_momenta), justify='right')
    table.add_column('coefficient', justify='right', style='cyan')
    return table


def _add_polynomial_rows(
    table: PrintableTable,
    coeffs: _Coefficients,
    *,
    coeff_spec: str | None = None,
    indices: Sequence[str] = (),
    truncated: bool = False,
    end_section: bool = False,
) -> None:
    from rich.text import Text

    if coeff_spec is None:
        coeff_spec = 'g'
    rows: list[tuple[str | Text, ...]] = [
        (*(str(exponent) for exponent in monomial), f'{coefficient:{coeff_spec}}')
        for monomial, coefficient in coeffs.items()
    ]
    num_exponents = len(table.columns) - len(indices) - 1
    if truncated:
        rows.append(('',) * num_exponents + (Text('…', style='dim'),))
    elif not rows:
        rows.append(('0',) * num_exponents + (Text('0', style='cyan'),))

    for i, row in enumerate(rows):
        prefix = indices if i == 0 else ('',) * len(indices)
        table.add_row(*prefix, *row, end_section=end_section and i == len(rows) - 1)


# ==========================
# === Formatting Tensors ===
# ==========================


def _format_tensor(
    components: Sequence[_TpsaBase[Any, Any]],
    shape: tuple[int, ...],
    labels: Sequence[str],
    *,
    names: Sequence[str] | None = None,
    style: FormatStyle = 'unicode',
    max_tpsa: int | None = None,
    max_terms: int | None = None,
    coeff_spec: str | None = None,
    force_momenta: tuple[str, ...] = (),
    tol: float | None = None,
) -> str | PrintableTable:
    """Format a tensor or named vector without stringifying rich display objects."""
    _validate_limits(max_tpsa, max_terms)
    if style not in ('unicode', 'code', 'math', 'table'):
        message = "Style must be 'unicode', 'code', 'math', or 'table'"
        raise ValueError(message)
    selected = components[:max_tpsa]
    omitted = len(selected) < len(components)
    if style == 'table':
        prefix = ('output',) if names is not None else tuple(f'i{i}' for i in range(len(shape)))
        table = _create_table(labels, prefix, force_momenta)
        if omitted:
            table.caption = f'Showing {len(selected)} of {len(components)} components (… omitted)'
        indices = product(*(range(n) for n in shape))
        for i, (index, tpsa) in enumerate(zip(indices, selected, strict=False)):
            coeffs, truncated = _select_coefficients(tpsa, max_terms, tol)
            row_indices = (
                (_format_table_label(names[i], force_momenta),)
                if names is not None
                else tuple(str(j) for j in index)
            )
            _add_polynomial_rows(
                table,
                coeffs,
                coeff_spec=coeff_spec,
                indices=row_indices,
                truncated=truncated,
                end_section=i < len(selected) - 1,
            )
        return table

    expressions = []
    for tpsa in selected:
        coeffs, truncated = _select_coefficients(tpsa, max_terms, tol)
        expressions.append(
            _format_expression(
                coeffs, labels, style, coeff_spec, force_momenta, truncated=truncated
            )
        )

    if names is not None:
        if style == 'math':
            rows = [
                rf'{_format_coord_latex(name, force_momenta)} &= {expression}'
                for name, expression in zip(names[: len(selected)], expressions, strict=True)
            ]
            if omitted:
                rows.append(r'\vdots')
            return LatexExpression(_latex_environment('aligned', rows))
        display_names = [
            format_coord(name, force_momenta) if style == 'unicode' else name for name in names
        ]
        rows = [
            f'{name} = {expression}'
            for name, expression in zip(display_names[: len(selected)], expressions, strict=True)
        ]
        if omitted:
            rows.append('...')
        return '\n'.join(rows)
    if style == 'math':
        return LatexExpression(_format_latex_tensor(expressions, shape))
    return _format_nested(expressions, shape)


def _format_nested(components: Sequence[str], shape: tuple[int, ...]) -> str:
    """Render a C-order prefix of a tensor with NumPy-like nesting."""

    def render(dims: tuple[int, ...], offset: int) -> str:
        if not dims:
            return components[offset] if offset < len(components) else '...'
        stride = prod(dims[1:])
        children: list[str] = []
        for i in range(dims[0]):
            start = offset + i * stride
            if stride and start >= len(components):
                children.append('...')
                break
            children.append(render(dims[1:], start))
        separator = ', ' if len(dims) == 1 else ',\n' + '\n' * (len(dims) - 2)
        body = separator.join(children)
        indented = '\n'.join(
            line if i == 0 or not line else ' ' + line for i, line in enumerate(body.split('\n'))
        )
        return '[' + indented + ']'

    return render(shape, 0)


def _latex_environment(name: str, rows: Sequence[str]) -> str:
    return rf'\begin{{{name}}}' + r' \\ '.join(rows) + rf'\end{{{name}}}'


def _format_latex_matrix(components: Sequence[str], shape: tuple[int, int]) -> str:
    nrows, ncols = shape
    if not nrows or not ncols:
        return _latex_environment('pmatrix', [])
    rows: list[str] = []
    for i in range(nrows):
        start = i * ncols
        if start >= len(components):
            rows.append(r'\vdots')
            break
        entries = list(components[start : start + ncols])
        if len(entries) < ncols:
            entries.append(r'\cdots')
        rows.append(' & '.join(entries))
    return _latex_environment('pmatrix', rows)


def _format_latex_tensor(components: Sequence[str], shape: tuple[int, ...]) -> str:
    if not shape:
        return components[0] if components else r'\ldots'
    if len(shape) == 1:
        return _format_latex_matrix(components, (shape[0], 1))
    matrix_shape = (shape[-2], shape[-1])
    if len(shape) == 2:
        return _format_latex_matrix(components, matrix_shape)
    stride = prod(matrix_shape)
    rows: list[str] = []
    if not prod(shape):
        return r'\varnothing'
    for i, prefix in enumerate(product(*(range(n) for n in shape[:-2]))):
        start = i * stride
        if start >= len(components):
            rows.append(r'\vdots')
            break
        label = ','.join(str(j) for j in prefix)
        matrix = _format_latex_matrix(components[start : start + stride], matrix_shape)
        rows.append(rf'T_{{{label},:,:}} &= {matrix}')
    return _latex_environment('aligned', rows)
