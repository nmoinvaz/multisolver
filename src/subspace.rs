//! The weakly determined directions of a problem at a point, and what uses them: the w weakest right singular
//! directions of the Jacobian by inverse subspace iteration on (J^T J)^-1 and Rayleigh-Ritz, the weakest singular
//! triples, left directions included, in the precision of the solves ([`weak_pairs`]), how far a wanted number of the
//! solution can drift along them while the residual stays small ([`WeakPairs::drift`]), Newton's method with its
//! steps' components along such a subspace removed, and the sensitivities y = J^-T e_k of single unknowns to the
//! residual (a change dF of the residual moves unknown k by -y . dF).
//!
//! The transpose solves use J's own factors (multidouble's `TransposeSolve`), so these routines factor J once.
//!
//! Removing a weak subspace from Newton's steps keeps the well-determined part of the solution converging without its
//! second-order error leaking into directions the equations fix only weakly (the reduced Newton step of Deuflhard,
//! Numer. Math. 22 (1974) 289, with the weak subspace given rather than found from the rank).
use crate::gcr::recip;
use crate::newton::{newton_with, Factored, NewtonOpts, NewtonReport};
use crate::prec::nan_max;
use crate::real::{hypot, ilog2, pow2};
use crate::Problem;
use multidouble::dd::DD;
use multidouble::dense::{eigh, DdMat, MAX_SWEEPS};
use multidouble::precision::{Precision, TransposeSolve};
use multidouble::simd::Native;
use rayon::prelude::*;
use std::cmp::Ordering;

/// The factors of J at a point, which solve with J and J^T, and ||J||_1 (the largest column sum of |J|, hi parts)
pub struct Factors<P: TransposeSolve<Native>> {
    pub n: usize,
    pub lu: P::Lu,
    pub norm1: f64,
}

impl<P: TransposeSolve<Native>> Factors<P> {
    /// J of `pr` at z, factored (in parallel with `par`, the factors the same)
    pub fn new<Pr: Problem<P> + ?Sized>(pr: &Pr, z: &[&[f64]], par: bool) -> Result<Self, String> {
        let n = pr.len();
        let (c, ld) = pr.jacobian(z, par)?;
        let norm1 = (0..n)
            .map(|j| c[0][j * ld..j * ld + n].iter().map(|v| v.abs()).sum::<f64>())
            .fold(0.0, nan_max);
        Ok(Factors {
            n,
            lu: P::lu_factor(n, ld, c, par)?,
            norm1,
        })
    }

    /// An estimate of ||J^-1||_1 from the factors, a lower bound that is usually exact: Hager's method (SIAM J. Sci.
    /// Stat. Comput. 5 (1984) 311) as Higham gives it (ACM Trans. Math. Softw. 14 (1988) 381). From x = (1, ..., 1) / n
    /// it alternates y = J^-1 x and z = J^-T sign(y), moving x to the unit vector of the largest |z_j|, until the
    /// estimate |y|_1 stops growing or that |z_j| does not exceed z . x (at most five times); then it takes the larger
    /// of that and 2 |J^-1 b|_1 / (3 n) for b_i = (-1)^i (1 + i / (n - 1)), which catches what a poor start misses.
    /// The solves are in P.
    pub fn inv_norm1(&self) -> f64 {
        let n = self.n;
        let l1 = |v: &[P::Scalar]| v.iter().map(|&x| P::to_dd(x).hi.abs()).sum::<f64>();
        let scalar = |v: f64| P::from_dd(DD::from_f64(v));
        let mut x: Vec<P::Scalar> = vec![scalar(1.0 / n as f64); n];
        let mut est = 0.0f64;
        let mut last = usize::MAX;
        for it in 0..5 {
            let y = self.solve(&x);
            let e = l1(&y);
            if it > 0 && e <= est {
                break;
            }
            est = e;
            let sgn: Vec<P::Scalar> = y
                .iter()
                .map(|&v| scalar(if P::to_dd(v).hi < 0.0 { -1.0 } else { 1.0 }))
                .collect();
            let z = self.solve_t(&sgn);
            let za: Vec<f64> = z.iter().map(|&v| P::to_dd(v).hi.abs()).collect();
            let j = (0..n).max_by(|&a, &b| za[a].total_cmp(&za[b])).unwrap_or(0);
            let zx: f64 = z.iter().zip(&x).map(|(&a, &b)| P::to_dd(a * b).hi).sum();
            if (it > 0 && za[j] <= zx) || j == last {
                break;
            }
            last = j;
            x = vec![P::ZERO; n];
            x[j] = P::ONE;
        }
        if n > 1 {
            // b scaled by 2 / (3 n) before the solve, so that the estimate's sum cannot overflow where the result
            // itself is finite
            let sc = 2.0 / (3 * n) as f64;
            let b: Vec<P::Scalar> = (0..n)
                .map(|i| {
                    let v = sc * (1.0 + i as f64 / (n - 1) as f64);
                    scalar(if i % 2 == 0 { v } else { -v })
                })
                .collect();
            est = est.max(l1(&self.solve(&b)));
        }
        est
    }

    /// An estimate of the 1-norm condition number ||J||_1 ||J^-1||_1, a lower bound (see [`Factors::inv_norm1`])
    pub fn cond1(&self) -> f64 {
        self.norm1 * self.inv_norm1()
    }

    /// J^-1 b
    pub fn solve(&self, b: &[P::Scalar]) -> Vec<P::Scalar> {
        let mut x = b.to_vec();
        P::lu_solve(&self.lu, &mut x);
        x
    }

    /// J^-T b, with J's factors
    pub fn solve_t(&self, b: &[P::Scalar]) -> Vec<P::Scalar> {
        let mut x = b.to_vec();
        P::lu_solve_t(&self.lu, &mut x);
        x
    }

    /// (J^T J)^-1 v for an f64 vector, rounded to f64
    fn normal(&self, v: &[f64]) -> Vec<f64> {
        let b: Vec<P::Scalar> = v.iter().map(|&x| P::from_dd(DD::from_f64(x))).collect();
        self.solve(&self.solve_t(&b)).iter().map(|&x| P::to_dd(x).hi).collect()
    }

    /// y = J^-T e_k: the sensitivity of unknown k to the residual, a change dF moving it by -y . dF
    pub fn sensitivity(&self, k: usize) -> Vec<P::Scalar> {
        let mut e = vec![P::ZERO; self.n];
        e[k] = P::ONE;
        self.solve_t(&e)
    }
}

/// Solves with a matrix and with its transpose, which is all that [`weak_pairs`] asks of it: [`Factors`], or a
/// structured matrix that is never formed
pub trait Inverse<P: Precision<Native>>: Sync {
    /// the order n of J
    fn order(&self) -> usize;
    /// J^-1 b
    fn solve(&self, b: &[P::Scalar]) -> Vec<P::Scalar>;
    /// J^-T b
    fn solve_t(&self, b: &[P::Scalar]) -> Vec<P::Scalar>;
}

impl<P: TransposeSolve<Native>> Inverse<P> for Factors<P> {
    fn order(&self) -> usize {
        self.n
    }
    fn solve(&self, b: &[P::Scalar]) -> Vec<P::Scalar> {
        Factors::solve(self, b)
    }
    fn solve_t(&self, b: &[P::Scalar]) -> Vec<P::Scalar> {
        Factors::solve_t(self, b)
    }
}

/// a deterministic sequence in [-1, 1) from a seed (xorshift)
fn wave(state: &mut u64) -> f64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// |v|_2 with the squares taken of v / max |v|, so that they neither overflow nor underflow (NaN propagates)
fn norm(v: &[f64]) -> f64 {
    let m = v.iter().map(|x| x.abs()).fold(0.0, nan_max);
    if m == 0.0 || !m.is_finite() {
        return m;
    }
    m * v.iter().map(|&x| (x / m) * (x / m)).sum::<f64>().sqrt()
}

/// the columns made orthonormal by modified Gram-Schmidt, twice
fn orthonormalize(v: &mut [Vec<f64>]) {
    for _ in 0..2 {
        for j in 0..v.len() {
            for i in 0..j {
                let c = dot(&v[i], &v[j]);
                let (head, tail) = v.split_at_mut(j);
                tail[0].iter_mut().zip(&head[i]).for_each(|(x, y)| *x -= c * y);
            }
            let nrm = norm(&v[j]);
            v[j].iter_mut().for_each(|x| *x /= nrm);
        }
    }
}

/// eigenvalues (ascending) and eigenvectors (columns of q) of a small symmetric matrix, from its lower triangle, by
/// multidouble's cyclic Jacobi rotations in double-double (`dense::eigh`); NaN where they are not finite
fn jacobi(a: Vec<Vec<f64>>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let w = a.len();
    match eigh(&DdMat::from_fn(w, w, |i, j| DD::from_f64(a[i][j])), MAX_SWEEPS) {
        Ok(e) => (
            e.w.iter().map(|x| x.hi).collect(),
            (0..w).map(|i| (0..w).map(|k| e.v.at(i, k).hi).collect()).collect(),
        ),
        Err(_) => (vec![f64::NAN; w], vec![vec![f64::NAN; w]; w]),
    }
}

/// The w weakest right singular directions of J at the factors: an orthonormal basis (f64 vectors, weakest first) and
/// its singular values. Inverse subspace iteration on (J^T J)^-1 from a deterministic start (`seed`), `iters`
/// products, then Rayleigh-Ritz on the subspace: the eigenvalues lambda of V^T (J^T J)^-1 V give sigma = lambda^-1/2.
/// The w products of an iteration run on rayon tasks; the result does not depend on it.
pub fn weak_subspace<P: TransposeSolve<Native>>(
    f: &Factors<P>,
    w: usize,
    iters: usize,
    seed: u64,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut st = seed.max(1);
    let mut v: Vec<Vec<f64>> = (0..w).map(|_| (0..f.n).map(|_| wave(&mut st)).collect()).collect();
    orthonormalize(&mut v);
    // the w products of each iteration are independent solves, each on its own rayon task
    for _ in 0..iters {
        v = v.par_iter().map(|x| f.normal(x)).collect();
        orthonormalize(&mut v);
    }
    let av: Vec<Vec<f64>> = v.par_iter().map(|x| f.normal(x)).collect();
    let t: Vec<Vec<f64>> = (0..w).map(|i| (0..w).map(|j| dot(&v[i], &av[j])).collect()).collect();
    let (lam, q) = jacobi(t);
    let mut order: Vec<usize> = (0..w).collect();
    order.sort_by(|&a, &b| lam[b].total_cmp(&lam[a]));
    let basis = order
        .iter()
        .map(|&k| (0..f.n).map(|i| (0..w).map(|j| v[j][i] * q[j][k]).sum()).collect())
        .collect();
    let sigma = order.iter().map(|&k| 1.0 / lam[k].sqrt()).collect();
    (basis, sigma)
}

/// The weakest singular directions of J on both sides, in P: J right\[i\] = sigma\[i\] left\[i\], weakest first
pub struct WeakPairs<P: Precision<Native>> {
    /// orthonormal, in the space of the unknowns
    pub right: Vec<Vec<P::Scalar>>,
    /// orthonormal, in the space of the equations
    pub left: Vec<Vec<P::Scalar>>,
    pub sigma: Vec<P::Scalar>,
}

/// The w weakest singular triples of J at the factors, where [`weak_subspace`] gives the right directions alone and
/// rounded to f64. A residual's component along left\[i\] is what the equations say about the unknowns' component
/// along right\[i\], magnified by 1 / sigma\[i\] in the step.
///
/// Block inverse iteration alternates J^-T and J^-1 with the columns made orthonormal between them, `iters` times from
/// a deterministic start (`seed`), so that J^-T J^-1 is never applied at once and the condition number is not squared.
/// Each round shrinks the other directions by (sigma_w / sigma_(w+1))^2. One-sided Jacobi rotations (M. R. Hestenes,
/// J. SIAM 6 (1958) 51) of J^-T times the right directions then give the pairs, the small singular values to about the
/// relative accuracy of the solves. The solves run on rayon tasks; the result does not depend on it.
pub fn weak_pairs<P: Precision<Native>>(f: &impl Inverse<P>, w: usize, iters: usize, seed: u64) -> WeakPairs<P> {
    let mut st = seed.max(1);
    let mut start = || P::from_dd(DD::from_f64(wave(&mut st)));
    let v = (0..w).map(|_| (0..f.order()).map(|_| start()).collect()).collect();
    pairs_from(f, v, iters)
}

impl<P: Precision<Native>> WeakPairs<P> {
    /// The same number of triples at other factors, such as the next Newton iterate's, by `iters` rounds from these
    /// right directions
    pub fn at(&self, f: &impl Inverse<P>, iters: usize) -> WeakPairs<P> {
        pairs_from(f, self.right.clone(), iters)
    }

    /// How far the number g . z of the solution moves for a residual of 2-norm 1, at the factors `f` of these triples.
    /// For a single unknown, g is its unit vector.
    pub fn drift(&self, f: &impl Inverse<P>, g: &[P::Scalar]) -> Drift {
        assert_eq!(g.len(), f.order(), "WeakPairs::drift: the length of g");
        let hi = |x: P::Scalar| P::to_dd(x).hi;
        // y = J^-T g = sum over all i of (g . right[i]) / sigma[i] left[i]
        let y = f.solve_t(g);
        let along = self.right.iter().zip(&self.sigma);
        let mut rest = y.clone();
        for q in &self.left {
            let c = dot_in::<P>(q, &rest);
            rest.iter_mut().zip(q).for_each(|(x, &q)| *x = *x - c * q);
        }
        Drift {
            along: along.map(|(r, &s)| (hi(dot_in::<P>(g, r)) / hi(s)).abs()).collect(),
            rest: norm(&rest.into_iter().map(hi).collect::<Vec<_>>()),
            most: norm(&y.into_iter().map(hi).collect::<Vec<_>>()),
        }
    }
}

/// How far a wanted number of the solution moves for a residual of 2-norm 1, to first order. A solve that stops at a
/// residual |F| has fixed the number only to |F| times `most`, however small |F| is, and rounding in F counts the
/// same. Where `along` holds nearly all of `most`, the equations leave the number free along those directions. The
/// values are in the units of the unknowns and of the equations as given.
#[derive(Clone, Debug)]
pub struct Drift {
    /// for a residual along each left direction, weakest first
    pub along: Vec<f64>,
    /// for the worst residual at right angles to all of these
    pub rest: f64,
    /// for the worst residual of all: the root of the sum of the squares of `along` and `rest`
    pub most: f64,
}

fn pairs_from<P: Precision<Native>>(f: &impl Inverse<P>, mut v: Vec<Vec<P::Scalar>>, iters: usize) -> WeakPairs<P> {
    orthonormalize_in::<P>(&mut v);
    let mut a: Vec<Vec<P::Scalar>> = v.par_iter().map(|x| f.solve_t(x)).collect();
    for _ in 0..iters {
        orthonormalize_in::<P>(&mut a);
        v = a.par_iter().map(|x| f.solve(x)).collect();
        orthonormalize_in::<P>(&mut v);
        a = v.par_iter().map(|x| f.solve_t(x)).collect();
    }
    // the columns of a = J^-T v made orthogonal are left / sigma
    let sc = unit_scale::<P>(a.iter().flatten());
    a.iter_mut().flatten().for_each(|x| *x = *x * sc);
    rotate::<P>(&mut a, &mut v);
    let gain = |x: &Vec<P::Scalar>| {
        let s = unit_scale::<P>(x);
        let y: Vec<P::Scalar> = x.iter().map(|&a| a * s).collect();
        rsqrt::<P>(dot_in::<P>(&y, &y)) * s * sc
    };
    let gains: Vec<P::Scalar> = a.iter().map(gain).collect();
    let mut order: Vec<usize> = (0..v.len()).collect();
    let hi = |x: P::Scalar| P::to_dd(x).hi;
    order.sort_by(|&i, &j| {
        let below = hi(gains[i] - gains[j]).partial_cmp(&0.0).unwrap_or(Ordering::Equal);
        hi(gains[i]).total_cmp(&hi(gains[j])).then(below)
    });
    let sorted = |m: &[Vec<P::Scalar>]| {
        let mut q: Vec<Vec<P::Scalar>> = order.iter().map(|&i| m[i].clone()).collect();
        orthonormalize_in::<P>(&mut q);
        q
    };
    WeakPairs {
        right: sorted(&v),
        left: sorted(&a),
        sigma: order.iter().map(|&i| gains[i]).collect(),
    }
}

fn dot_in<P: Precision<Native>>(a: &[P::Scalar], b: &[P::Scalar]) -> P::Scalar {
    P::dot(a.iter().copied().zip(b.iter().copied()))
}

/// 1 / sqrt(a) in P: the f64 value refined by Newton's iteration, each step doubling the correct bits
fn rsqrt<P: Precision<Native>>(a: P::Scalar) -> P::Scalar {
    let half = P::from_dd(DD::from_f64(0.5));
    let mut x = P::from_dd(DD::from_f64(1.0 / P::to_dd(a).hi.sqrt()));
    for _ in 0..=P::PARTS.trailing_zeros() {
        x = x + x * (P::ONE - a * x * x) * half;
    }
    x
}

/// the power of two that brings the largest |x| into [1, 2), so that x . x neither overflows nor underflows (1 where it
/// is zero or not finite)
fn unit_scale<'a, P: Precision<Native>>(x: impl IntoIterator<Item = &'a P::Scalar>) -> P::Scalar {
    let m = x.into_iter().map(|&a| P::to_dd(a).hi.abs()).fold(0.0, nan_max);
    if m > 0.0 && m.is_finite() {
        P::from_dd(DD::from_f64(pow2(-ilog2(m).clamp(-1000, 1000))))
    } else {
        P::ONE
    }
}

/// the columns made orthonormal in P by modified Gram-Schmidt, twice
fn orthonormalize_in<P: Precision<Native>>(v: &mut [Vec<P::Scalar>]) {
    for _ in 0..2 {
        for j in 0..v.len() {
            let (head, tail) = v.split_at_mut(j);
            let x = &mut tail[0];
            let sc = unit_scale::<P>(x.iter());
            x.iter_mut().for_each(|a| *a = *a * sc);
            for q in head.iter() {
                let c = dot_in::<P>(q, x);
                x.iter_mut().zip(q).for_each(|(a, &b)| *a = *a - c * b);
            }
            let s = rsqrt::<P>(dot_in::<P>(x, x));
            x.iter_mut().for_each(|a| *a = *a * s);
        }
    }
}

/// Rotations of the columns of v that make those of a orthogonal to P's rounding (one-sided Jacobi). The angles are
/// f64, so near the end each sweep gains about 50 bits, and the rotations are orthogonal to P's rounding.
fn rotate<P: Precision<Native>>(a: &mut [Vec<P::Scalar>], v: &mut [Vec<P::Scalar>]) {
    let hi = |x: P::Scalar| P::to_dd(x).hi;
    let small = pow2(4 - 52 * P::PARTS as i32);
    for _ in 0..30 + P::PARTS {
        let mut turned = false;
        for j in 1..a.len() {
            for i in 0..j {
                let (p, q) = (dot_in::<P>(&a[i], &a[i]), dot_in::<P>(&a[j], &a[j]));
                let r = hi(dot_in::<P>(&a[i], &a[j]));
                // NaN ends the sweeps, and shows in the result
                if r.abs() > small * hi(p).sqrt() * hi(q).sqrt() {
                    turned = true;
                    let z = hi(q - p) / (2.0 * r);
                    let t = P::from_dd(DD::from_f64(z.signum() / (z.abs() + hypot(z, 1.0))));
                    let c = rsqrt::<P>(P::ONE + t * t);
                    let s = c * t;
                    for m in [&mut *a, &mut *v] {
                        let (x, y) = m.split_at_mut(j);
                        for (g, h) in x[i].iter_mut().zip(y[0].iter_mut()) {
                            (*g, *h) = (c * *g - s * *h, s * *g + c * *h);
                        }
                    }
                }
            }
        }
        if !turned {
            break;
        }
    }
}

/// x minus its component in the span of the linearly independent f64 vectors of `basis`, in P. Each vector is scaled
/// exactly by a power of two to max |b| in [1, 2), so that q . q neither overflows nor underflows; the vectors,
/// orthonormal at most to f64's rounding, are made orthogonal in P by Gram-Schmidt, and each component is divided by
/// q . q, so x's component along the span is removed to P's rounding.
pub fn remove<P: Precision<Native>>(x: &mut [P::Scalar], basis: &[Vec<f64>]) {
    let dot = |a: &[P::Scalar], b: &[P::Scalar]| P::dot(a.iter().copied().zip(b.iter().copied()));
    // (q, 1 / (q . q)) of each basis vector
    let mut qs: Vec<(Vec<P::Scalar>, P::Scalar)> = Vec::with_capacity(basis.len());
    for b in basis {
        let m = b.iter().map(|v| v.abs()).fold(0.0, nan_max);
        let sc = if m > 0.0 && m.is_finite() {
            pow2(-ilog2(m).clamp(-1000, 1000))
        } else {
            1.0
        };
        let mut q: Vec<P::Scalar> = b.iter().map(|&v| P::from_dd(DD::from_f64(v * sc))).collect();
        for (p, inv) in &qs {
            let c = dot(p, &q) * *inv;
            q.iter_mut().zip(p).for_each(|(qi, &pi)| *qi = *qi - c * pi);
        }
        let inv = recip::<P>(dot(&q, &q));
        qs.push((q, inv));
    }
    for (q, inv) in &qs {
        let c = dot(q, x) * *inv;
        x.iter_mut().zip(q).for_each(|(xi, &qi)| *xi = *xi - c * qi);
    }
}

/// A Newton matrix whose corrections have their components along a subspace removed
pub struct Deflated<F> {
    pub inner: F,
    pub basis: Vec<Vec<f64>>,
}

impl<P: Precision<Native>, F: Factored<P>> Factored<P> for Deflated<F> {
    fn solve_neg(&self, r: &[P::Scalar]) -> Vec<P::Scalar> {
        let mut x = self.inner.solve_neg(r);
        remove::<P>(&mut x, &self.basis);
        x
    }
    fn try_solve_neg(&self, r: &[P::Scalar]) -> Result<Vec<P::Scalar>, String> {
        let mut x = self.inner.try_solve_neg(r)?;
        remove::<P>(&mut x, &self.basis);
        Ok(x)
    }
    fn last_converged(&self) -> bool {
        self.inner.last_converged()
    }
}

/// Newton's method, damped as [`crate::newton::newton`], with every step's and every simplified correction's
/// components along the orthonormal `basis` removed: the unknowns never move along it.
pub fn newton_deflated<P: Precision<Native>, Pr: Problem<P> + ?Sized>(
    pr: &Pr,
    z: &mut Vec<Vec<f64>>,
    opts: &NewtonOpts,
    basis: &[Vec<f64>],
) -> Result<NewtonReport, String> {
    newton_with::<P, Pr, _>(pr, z, opts, |z| {
        Ok(Deflated {
            inner: crate::newton::exact::<P, Pr>(pr, z, opts.par)?,
            basis: basis.to_vec(),
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// the checks of a decomposition of s [[2, 1], [1, 2]]: [the eigenvalues s and 3 s to 1e-15 relative, the
    /// eigenvector of s along (1, -1) to 1e-15]
    fn jacobi_checks(lam: &[f64], q: &[Vec<f64>], s: f64) -> [bool; 2] {
        let mut l: Vec<f64> = lam.iter().map(|&x| x / s).collect();
        l.sort_by(f64::total_cmp);
        let k = if lam[0] < lam[1] { 0 } else { 1 };
        [
            (l[0] - 1.0).abs() < 1e-15 && (l[1] - 3.0).abs() < 1e-15,
            (q[0][k] + q[1][k]).abs() < 1e-15,
        ]
    }

    /// The eigenvalues of s [[2, 1], [1, 2]] are s and 3 s, with eigenvectors (1, -1) and (1, 1) over sqrt 2, at s = 1
    /// and at s = 1e200 and 1e-200, where the squares of the entries overflow and underflow. The controls: wrong
    /// eigenvalues (3 s off by 1e-12) fail the first check, the identity as eigenvectors the second.
    /// Pass: a NaN or infinite entry, where eigh fails, gives NaN eigenvalues and eigenvectors, so that the singular
    /// values say the subspace failed. The control: the finite matrix with that entry 1 gives no NaN.
    #[test]
    fn jacobi_of_a_non_finite_matrix_is_nan() {
        let with = |v: f64| jacobi(vec![vec![2.0, v], vec![v, 2.0]]);
        let all_nan = |(lam, q): (Vec<f64>, Vec<Vec<f64>>)| lam.iter().chain(q.iter().flatten()).all(|x| x.is_nan());
        assert!(all_nan(with(f64::NAN)) && all_nan(with(f64::INFINITY)));
        let (lam, q) = with(1.0);
        assert!(
            !lam.iter().chain(q.iter().flatten()).any(|x| x.is_nan()),
            "control did not fire"
        );
    }

    #[test]
    fn jacobi_on_a_known_matrix() {
        for s in [1.0, 1e200, 1e-200] {
            let (lam, q) = jacobi(vec![vec![2.0 * s, s], vec![s, 2.0 * s]]);
            assert_eq!(jacobi_checks(&lam, &q, s), [true; 2], "s {s:e}: {lam:?} {q:?}");
        }
        let (lam, q) = jacobi(vec![vec![2.0, 1.0], vec![1.0, 2.0]]);
        let wrong: Vec<f64> = lam.iter().map(|&x| if x > 2.0 { x + 3e-12 } else { x }).collect();
        assert_eq!(
            jacobi_checks(&wrong, &q, 1.0),
            [false, true],
            "eigenvalue control did not fire"
        );
        let id = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        assert_eq!(
            jacobi_checks(&lam, &id, 1.0),
            [true, false],
            "eigenvector control did not fire"
        );
    }

    /// Two vectors scaled by 1e200 and 1e-200, where their squares overflow and underflow, come out orthonormal to
    /// 1e-15. The control: the same check fails for the vectors before orthonormalization.
    #[test]
    fn orthonormalize_at_extreme_scales() {
        let check =
            |v: &[Vec<f64>]| (0..2).all(|i| (0..2).all(|j| (dot(&v[i], &v[j]) - (i == j) as u8 as f64).abs() < 1e-15));
        for s in [1e200, 1e-200] {
            let start = vec![vec![s, 2.0 * s, 0.0], vec![s, 0.0, 3.0 * s]];
            let mut v = start.clone();
            orthonormalize(&mut v);
            assert!(check(&v), "s {s:e}: {v:?}");
            assert!(!check(&start), "control did not fire");
        }
    }

    /// the largest component of x along the f64 vectors of `basis`, each formed in P
    fn along<P: Precision<Native>>(x: &[P::Scalar], basis: &[Vec<f64>]) -> f64 {
        basis
            .iter()
            .map(|b| {
                P::to_dd(P::dot(
                    b.iter().map(|&v| P::from_dd(DD::from_f64(v))).zip(x.iter().copied()),
                ))
                .hi
                .abs()
            })
            .fold(0.0, nan_max)
    }

    /// Pass: with the basis (1, 1, 0) / sqrt 2 and (1, -1, 1) / sqrt 3 rounded to f64, orthonormal only to about
    /// 1e-16, and the same vectors scaled by 2^-600 and 2^600 (where q . q would underflow and overflow),
    /// `remove` leaves x = 3 b_1 - 2 b_2 + (1, -1, -2) with components along both below 1e-30 in double-double, and
    /// its part (1, -1, -2) off the span to 1e-15. The controls: x itself fails the first check, and an all-NaN
    /// result fails both.
    #[test]
    fn remove_is_exact_in_p_for_an_f64_basis() {
        let basis = vec![
            vec![1.0 / 2f64.sqrt(), 1.0 / 2f64.sqrt(), 0.0],
            vec![1.0 / 3f64.sqrt(), -1.0 / 3f64.sqrt(), 1.0 / 3f64.sqrt()],
        ];
        let e = [1.0, -1.0, -2.0];
        let x0: Vec<DD> = (0..3)
            .map(|i| {
                DD::from_f64(3.0) * DD::from_f64(basis[0][i]) - DD::from_f64(2.0) * DD::from_f64(basis[1][i])
                    + DD::from_f64(e[i])
            })
            .collect();
        // [the components along the basis below 1e-30, the part off the span kept to 1e-15]
        let checks = |x: &[DD]| {
            let rest = (0..3).map(|i| (x[i] - DD::from_f64(e[i])).hi.abs()).fold(0.0, nan_max);
            [along::<crate::Double>(x, &basis) <= 1e-30, rest <= 1e-15]
        };
        for scale in [1.0, 2f64.powi(-600), 2f64.powi(600)] {
            let scaled: Vec<Vec<f64>> = basis.iter().map(|b| b.iter().map(|v| v * scale).collect()).collect();
            let mut x = x0.clone();
            remove::<crate::Double>(&mut x, &scaled);
            assert_eq!(checks(&x), [true; 2], "scale {scale:e}: {x:?}");
        }
        assert!(!checks(&x0)[0], "control did not fire");
        assert_eq!(
            checks(&[DD::from_f64(f64::NAN); 3]),
            [false; 2],
            "NaN control did not fire"
        );
    }
}
