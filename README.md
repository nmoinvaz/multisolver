# multisolver

[![Build](https://github.com/nmoinvaz/multisolver/actions/workflows/build.yml/badge.svg)](https://github.com/nmoinvaz/multisolver/actions/workflows/build.yml)
[![Lint](https://github.com/nmoinvaz/multisolver/actions/workflows/lint.yml/badge.svg)](https://github.com/nmoinvaz/multisolver/actions/workflows/lint.yml)
[![codecov](https://codecov.io/gh/nmoinvaz/multisolver/graph/badge.svg)](https://codecov.io/gh/nmoinvaz/multisolver)
[![crates.io](https://img.shields.io/crates/v/multisolver.svg)](https://crates.io/crates/multisolver)
[![docs.rs](https://docs.rs/multisolver/badge.svg)](https://docs.rs/multisolver)

Solvers of nonlinear systems F(z) = 0 in double-, quad- and octo-double precision.

A problem implements a few traits in one of [multidouble](https://github.com/nmoinvaz/multidouble)'s precisions
(`Double`, `Quad`, `Octo`), and the solvers need nothing else of it.
[multishoot](https://github.com/nmoinvaz/multishoot)'s multiple-shooting layout is one such problem.

| Trait | What the problem gives | What needs it |
|---|---|---|
| `Problem` | the residual F(z) and its exact Jacobian | every solver |
| `Jvp` | the Jacobian-vector product J v | the Krylov solver, the series of a branch, the exact tangent |
| `ResidualJet` | the residual's Taylor series in a parameter | the series of a branch, the exact tangent |
| `Family` | the residual, the Jacobian and dF/dp at any parameter | continuation through folds |

A problem that keeps the lower orders of its series between calls can override `ResidualJet::jet_orders`, so that a
series of order N costs N orders rather than N evaluations of growing length.

## Solving F(z) = 0

| Module | What it does |
|---|---|
| `newton` | the Newton step, the damped Newton loop (Deuflhard's correction rule, a residual rule, or the trial's own correction, which accepts a step whose next correction is smaller), the chord and Shamanskii methods that reuse a factorization, the Newton matrix factored in f64, double-double or another precision for a residual in quad- or octo-double, NLEQ-ERR's scaled norms for unknowns of different sizes, an a-posteriori error estimate from the simplified corrections, and the floor rule that ends a run at its precision's floor and says why it stopped, and a rule that stops a run far from a solution after a few slow steps |
| `ladder` | Newton's method through a ladder of precisions: double-, quad- and octo-double residuals, or Jacobians formed and factored in double- and quad-double, each stage ended at its floor and continued in the next, with chord steps on the factors in hand, and the caller's own factors for any stage and an observer of its steps that can end a stage |
| `kantorovich` | the a-posteriori Kantorovich quantities of a Newton run, theta, `[h]` and `[omega]` (Deuflhard), lower bounds from the norms its report keeps (proved in Lean), and the error estimate they give |
| `confirm` | whether a solve has fixed the number it was made for: three solves, from starts moved to both sides and on a finer grid, must return the same one, with the spread by start and by grid |
| `quasi` | Newton's method with Broyden's good updates between its factorizations (Deuflhard's QNERR), one residual and one solve per step and no Jacobian |
| `gcr` | GMRES in its GCR form on exact Jacobian-vector products, with an adaptive Krylov direction where GMRES stagnates, and the Newton method whose solves it refines from an approximate factorization |
| `krylov` | the Newton-Krylov method: each step solved by `gcr` on exact Jacobian-vector products as closely as it needs, with one preconditioner kept over the run and over later ones, formed again only when a solve runs out of products, and the Krylov vectors held in a cheaper precision than the step if wanted |
| `homotopy` | a homotopy in a held offset, F(z) - a - (1 - t) b from a start that solves it at t = 0, with a tangent predictor, a Newton corrector and step control that stops at a fold |
| `lm` | the Levenberg-Marquardt method, for starts where Newton's method stalls or its Jacobian is singular, its steps solved in double-double in any precision, handing over to Newton near the root |
| `equil` | row and column scalings that equilibrate a matrix: Ruiz's iteration in the max norm and Curtis and Reid's least-squares scaling, with a floor that keeps negligible entries from steering it, rounded to powers of two if wanted |
| `subspace` | the weakest singular directions of the Jacobian, on the right in f64 or on both sides in the precision of the solves, how far a wanted number of the solution can drift along them while the residual stays small, Newton's method with them removed from its steps, the sensitivities of single unknowns, and the 1-norm condition estimate |

Newton's method takes the same steps in every precision until it reaches that precision's floor.

![Newton's method in three precisions](docs/graphs/ladder.svg)

In octo-double, the Newton matrix factored in double-double reaches the same accuracy in 95% less time.

![Time to accuracy in octo-double](docs/graphs/time.svg)

## Following a branch

| Module | What it does |
|---|---|
| `anm` | the asymptotic numerical method: the Taylor series of a solution branch in the problem's parameter (its first order solved or given by the caller), and its radius, and its chained steps, each within Cochelin's bound and corrected by Newton's method, with the step control of a continuation |
| `predict` | continuation predictors: Lagrange extrapolation, the cubic Hermite, and the exact tangent |
| `walk` | natural continuation in the parameter with the caller's solve: the Lagrange predictor through the last points, a step length from the prediction's error and Newton's contraction, refused steps halved and reported with their reasons, changes of grid under way, and a resumed walk that repeats the unbroken one bit for bit |
| `arclength` | pseudo-arclength continuation through folds: the bordered corrector, step control by the corrector's contraction, fold detection by the tangent's sign, and the fold's location |
| `singularity` | the nearest singularities of a series from its coefficients: Pade poles that recur across the approximants' orders, the root test's radius, the ratio method of Domb and Sykes, and a recurrence for a conjugate pair, the exponent that tells a square-root point from a pole (ratio fit and Dlog Pade), and quadratic Pade approximants that continue a branch onto its mirror sheet |
| `locate` | the nearest singularity of a series from its coefficients in f64, double-, quad- and octo-double: its place, its exponent and whether it is real or one of a conjugate pair, by the ratio method of Domb and Sykes or a three-term recurrence fitted over a grid of windows and degrees, with an error bar from its disagreement with the nearby windows and degrees and from the response of the chosen window to the noise of the series, an estimator range and not a bound |
| `extrap` | limits of sequences in any precision: Richardson's extrapolation to a zero step (Neville-Aitken) and Bulirsch and Stoer's rational extrapolation, Wynn's epsilon algorithm, Levin's t, u and v transforms of partial sums, the exponent of a leading correction from three points at a time, the least-squares polynomial's limit for data with noise, and QUADPACK's rule for the estimate to keep |

Pseudo-arclength continuation follows a branch through both of its folds and locates them, where continuation in the
parameter stops at the first. Its step control reads the correction rule's contraction, so the corrector damps by that
rule. The start is solved apart from it by `arclength::solve_start`, by either rule, so a guess the correction rule
refuses can be solved by the residual rule.

![Pseudo-arclength continuation through two folds](docs/graphs/fold.svg)

## Finding all the roots

| Module | What it does |
|---|---|
| `deflation` | further roots from the same start: the problem with its known roots deflated (Farrell, Birkisson and Funke), its residual and Jacobian exact so that any solver runs on it, its Newton matrix also solved through the problem's own factors (Sherman-Morrison) so that structured or lowered factors keep serving, and the roots collected one search at a time |
| `winding` | the number of zeros of an analytic function inside a polygon by the argument principle, with adaptive sampling that catches close pairs and rows of zeros, their first moment, and Muller's method for one zero |
| `circle` | the winding number of an analytic function on a circle, with the step, alias and verification rules of `winding`, and the zeros inside from the trapezoid rule's power sums, each with an error estimate |
| `eig` | the eigenvalues of an analytic matrix family T(z) inside a circle by Beyn's contour integral, with rank detection on the moments and the rule on every other point as an error estimate, and one eigenpair's polish by Newton's method on the bordered system or by residual inverse iteration, over a trait that solves T(z) X = V |

Deflation finds all five roots of z⁵ = 1 from one start.

![Five roots of z^5 = 1 from one start](docs/graphs/deflation.svg)

The argument principle counts the zeros inside a square, its samples densest by a close pair of zeros.

![Counting zeros by the argument principle](docs/graphs/winding.svg)

**Status:** early. The API may change between minor versions until 1.0.

## Building

```
cargo test --release
cargo test --release --features portable
cargo clippy --all-targets -- -D warnings
```

The tests are planted-truth problems with a known answer. Each accuracy check has a control that feeds it a wrong
result and must fail.

The graphs are planted problems too: `cargo run --release --example graphs` computes their data, and
`python3 scripts/graphs.py` draws them into `docs/graphs`.

The lower bounds of `kantorovich` are proved in Lean 4 on Mathlib, in exact arithmetic, in [`lean`](lean): `lake build`
there checks them and their controls.

## Python

The folder `python` has bindings for numpy arrays: Newton's method on Python functions, the walk, the tests of a result,
the zero counts and the limits ([python/README.md](python/README.md)). From a clone, `pip install ./python`.

## Related crates

- [multidouble](https://github.com/nmoinvaz/multidouble) is the double-, quad- and octo-double arithmetic this crate
  is written over, scalar and on 8-lane SIMD vectors with bitwise the same results on every backend.
- [multishoot](https://github.com/nmoinvaz/multishoot) solves boundary-value problems by multiple shooting, and its
  layout is a `Problem` that this crate's solvers take.

## License

BSD 3-Clause, see [LICENSE](LICENSE).
