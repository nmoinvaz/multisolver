"""Nonlinear solvers in double-, quad- and octo-double on numpy arrays, backed by the Rust crate multisolver.

A vector is a float64 array of shape (parts, n), each number the exact sum of its parts: 2 parts are double-double
(about 32 digits), 4 quad-double (64) and 8 octo-double (128). The parts of a start choose the precision of its solve. A
double-double pair (hi, lo) of arrays is such an array to numpy, so the package multidouble's results pass as they are.
A single number is a float or a pair (hi, lo).

- ``newton``: F(z) = 0 by Newton's method, from functions for the residual and the Jacobian;
- ``walk``: a branch F(z, p) = 0 followed in its parameter p, with its own predictor and step control;
- ``confirm``: whether a solve has fixed its number, by solves from starts on both sides and on a finer grid;
- ``weak_directions``: the directions that a matrix barely sees, and how far a number can drift along them;
- ``winding``, ``circle``, ``muller``: the number and the places of an analytic function's zeros;
- ``neville``, ``rational``, ``wynn``, ``levin``, ``settle``, ``poly_limit``, ``leading_exponent``: limits of sequences;
- ``singularity``: the nearest singularity of a power series, from its coefficients.

An exception raised in a function given to a solver ends the run and is raised again from the call. ``NotConverged`` is
the exception: from the solve given to ``walk`` or ``confirm`` it is an answer, and refuses the step or fails the test.
"""

import numpy as np

from ._multisolver import (
    NotConverged,
    circle,
    confirm,
    leading_exponent,
    levin,
    muller,
    neville,
    newton,
    poly_limit,
    rational,
    settle,
    singularity,
    walk,
    weak_directions,
    winding,
    wynn,
)

__all__ = [
    "NotConverged",
    "circle",
    "confirm",
    "leading_exponent",
    "levin",
    "muller",
    "neville",
    "newton",
    "poly_limit",
    "rational",
    "settle",
    "singularity",
    "walk",
    "weak_directions",
    "winding",
    "wynn",
]


def _f64(v, name):
    """v as a contiguous float64 array for the Rust functions. A dtype that float64 cannot hold is refused, since its
    digits would be lost without a word: split such numbers into parts first."""
    if isinstance(v, np.ma.MaskedArray):
        raise TypeError(f"{name} must not have masked values")
    a = np.asarray(v)
    if a.dtype.kind not in "biuf" or a.dtype.kind == "f" and a.dtype.itemsize > 8:
        raise TypeError(f"{name} must be float64 numbers, not {a.dtype}")
    if a.dtype.kind in "iu" and a.size and (a.max() > 2**53 or a.min() < -(2**53)):
        raise TypeError(f"{name} must not have integers beyond 2**53, which float64 rounds")
    if a.ndim == 0:
        raise TypeError(f"{name} must be an array, not a single number")
    a = np.ascontiguousarray(a, dtype=np.float64)
    return a if a.flags.aligned else a.copy()
