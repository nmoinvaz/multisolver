# multisolver for Python

Nonlinear solvers in double-, quad- and octo-double on numpy arrays, backed by the Rust crate
[multisolver](https://github.com/nmoinvaz/multisolver).

A vector is a float64 array of shape `(parts, n)`, each number the exact sum of its parts: 2 parts are double-double
(about 32 digits), 4 quad-double (64) and 8 octo-double (128). The parts of a start choose the precision of its solve.
The `(hi, lo)` pairs of the package [multidouble](https://github.com/nmoinvaz/multidouble/tree/main/python) are such
arrays to numpy, so its results pass as they are.

```python
import multidouble as md
import multisolver as ms
import numpy as np


# x^2 = 2 in double-double
def residual(z):
    return md.sub(*md.mul(*z, *z), np.array([2.0]), np.zeros(1))


def jacobian(z):
    return np.diag(2 * z[0])


r = ms.newton(residual, jacobian, np.array([[1.5], [0.0]]))
print(r.converged, r.z[:, 0])  # True, the two parts of sqrt(2)
```

Install it from a clone with `pip install ./python`, which needs a Rust toolchain.

## Solving

- `newton(residual, jacobian, z0, *, factor=None, every=1, tol=1e-28, ...)`: Newton's method with damping. The Jacobian
  may have fewer parts than the residual, down to a plain float64 matrix: the steps then converge more slowly, to the
  residual's accuracy all the same. `factor="f64"` or `"dd"` factors it in that precision only, and `every=k` forms it
  every k steps. The result has `z`, `converged`, `stop` (why it ended) and the norms of each step.
- `walk(solve, points, to, *, check=None, taken=None, order=4, step=0.0625, ...)`: a branch F(z, p) = 0 followed from
  solved points `(p, z)` to the parameter `to`. It predicts each start through the last points, chooses the steps, halves
  a refused one, and ends where a step of `step_min` fails, as at a fold. `solve(p, z)` can return `newton`'s result.

## Trusting a result

A small residual does not show that a solve has fixed the number it was made for.

- `confirm(solve, number, moved, at, *, push=1e-3, tol=1e-6, scale=0.0)`: three solves, from the number moved up and
  down and on a finer grid, which must return the same one. `by_start` is what the start leaves in the answer and
  `by_grid` the grid's error. A state can be any Python object.
- `weak_directions(a, count=3, *, parts=2)`: the directions that a matrix barely sees. Its `drift(k)` tells how far
  unknown k moves for a residual of norm 1, along each and at most, so that the residual of a finished solve times
  `drift(k).most` is the uncertainty of the unknown.

```python
a = np.array([[1.0, 1.0], [1.0, 1.0 + 2.0**-30]])
d = ms.weak_directions(a, 1).drift(0)
print(d.most)  # 1.5e9: a residual of 1e-10 leaves unknown 0 free by 0.15
```

## Zeros, limits and singularities

- `winding(g, vertices)`, `circle(g, c, r)`, `muller(g, z0, h)`: the number of zeros of an analytic function inside a
  polygon, the zeros inside a circle, and one zero near a point. `g` returns a complex number, or the pair
  `(ln|g|, arg g)` where that would overflow.
- `neville(t, f)`, `rational(t, f)`, `wynn(s)`, `levin(s)`: limits of sequences, an estimate per term, of which `settle`
  picks the one that moves least. `poly_limit` fits noisy data, and `leading_exponent` reads the order of the error.
- `singularity(c)`: the nearest singularity of a power series from its coefficients, with its exponent and error bars.

## Errors

An exception raised in a function given to a solver ends the run and is raised again from the call. `NotConverged` is
the exception: from the solve given to `walk` or `confirm` it is an answer, and refuses the step or fails the test.

Complex, masked, object and long double arrays are refused, since float64 would drop part of them without a word.
