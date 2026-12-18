"""Internal numerical scalar classification and lossless real conversion."""

from typing import SupportsComplex, SupportsFloat

import numpy as np


def is_complex_scalar(value: object) -> bool:
    """Classify complex NumPy scalars before testing SupportsFloat."""
    return isinstance(value, (complex, np.complexfloating)) or (
        isinstance(value, SupportsComplex) and not isinstance(value, SupportsFloat)
    )


def as_real_scalar(value) -> float:
    """Reject a nonzero imaginary component instead of silently casting it away."""
    if is_complex_scalar(value):
        value = complex(value)
        if value.imag != 0:
            message = 'Cannot assign complex coefficients to a real TPSA'
            raise TypeError(message)
        value = value.real
    return float(value)
