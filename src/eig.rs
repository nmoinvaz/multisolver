//! Eigenvalues of an analytic matrix family T(lambda) inside a circle, and the polish of one eigenpair: the nonlinear
//! eigenvalue problem T(lambda) x = 0, written over a [`Nep`] that solves T(z) X = V and applies T(z) and T'(z).
//!
//! * [`beyn`]: Beyn's contour integral (W.-J. Beyn, Linear Algebra Appl. 436 (2012) 3839). With p probe columns V,
//!   the moments A_k = (2 pi i)^-1 contour integral of ((z - c) / r)^k T(z)^-1 V dz (k = 0, 1) by the trapezoid rule
//!   on N points of |z - c| = r, the first taken in the circle's own coordinate so that it neither underflows at a
//!   tiny radius nor cancels at a far centre; the reduced eigenvalues mu map back to lambda = c + r mu. For simple eigenvalues inside, A_0 = X Y^H V and A_1 = X diag(lambda) Y^H V, so the rank of A_0
//!   is their number (at most p) and they are the eigenvalues of U_0^H A_1 W_0 S_0^-1, A_0 = U_0 S_0 W_0^H truncated
//!   to its rank. The rank counts the singular values above `rank_rel` s_0 and above `abs_tol` N max |X_j|, the
//!   largest term of the sum: an empty circle leaves only quadrature and rounding noise in A_0. The rule on every
//!   other point gives a second set of eigenvalues, whose distance to the first estimates the error. The reduction
//!   needs X (the eigenvectors inside) and Y^H V (the left eigenvectors against the probes) both of full rank k: k
//!   at most n and at most p, linearly independent eigenvectors, probes in general position. An unsaturated rank does
//!   not show completeness when these fail (T(z) = diag(z^2 - 1, 1) on |z| = 2 has two simple eigenvalues with one
//!   eigenvector, and A_0 = 0). Eigenvalues of the reduced matrix outside the circle (leakage of the quadrature)
//!   are not returned; they are listed apart. For a real
//!   family ([`Nep::real`], T(conj z) = conj T(z)) with a real centre, the lower half of the circle adds the
//!   conjugates of the upper half's terms, which halves the solves.
//! * [`newton`]: Newton's method on the bordered system [T(lambda) x = 0, u^H x = 1], in the form of A. Ruhe's
//!   nonlinear inverse iteration (SIAM J. Numer. Anal. 10 (1973) 674): z = T(lambda)^-1 T'(lambda) x,
//!   lambda <- lambda - 1 / (u^H z), x <- z / (u^H z). One solve per step, quadratic for a simple eigenvalue.
//! * [`rii`]: residual inverse iteration (A. Neumaier, SIAM J. Numer. Anal. 22 (1985) 914), with the shift fixed at
//!   its start: lambda_(k+1) from u^H T(s)^-1 T(lambda) x_k = 0 by Newton's method, x_(k+1) = x_k - T(s)^-1
//!   T(lambda_(k+1)) x_k. Linear, at a rate proportional to |lambda - s|, and needs only solves at s.
//!
//! A step below `tol` (relative to max(1, |lambda|)) ends a polish, and so does a step below `stall` that no longer
//! halves after three steps: an ill-conditioned eigenvalue is fixed only to its condition times the rounding, and the
//! last step is kept as its accuracy. Either ends it as converged only if the scale-aware residual, |T(lambda) x| /
//! |x| over T's scale at lambda (from a fixed probe w: |T w| / |w| + max(1, |lambda|) |T' w| / |w|), is at most
//! `res_tol`.
//!
//! Matrices are column-major `Vec<C64>`: entry (i, j) of an n-row matrix at `j * n + i`. The small dense kernels
//! here (a QR by modified Gram-Schmidt, a one-sided Jacobi SVD, a Hessenberg reduction and a shifted QR iteration for
//! the eigenvalues of the reduced matrix) work on matrices of the probes' size, not on T.

pub use crate::winding::C64;

/// The family T(z): its solve, its action and its derivative's action, at complex z
pub trait Nep {
    /// the order n of T
    fn n(&self) -> usize;
    /// T(z)^-1 V for the p columns of V (column-major, n rows)
    fn solve(&self, z: C64, v: &[C64], p: usize) -> Result<Vec<C64>, String>;
    /// T(z) x
    fn apply(&self, z: C64, x: &[C64]) -> Result<Vec<C64>, String>;
    /// T'(z) x
    fn apply_deriv(&self, z: C64, x: &[C64]) -> Result<Vec<C64>, String>;
    /// whether T(conj z) = conj T(z) (a family with real coefficients)
    fn real(&self) -> bool {
        false
    }
}

fn add(a: C64, b: C64) -> C64 {
    (a.0 + b.0, a.1 + b.1)
}
fn sub(a: C64, b: C64) -> C64 {
    (a.0 - b.0, a.1 - b.1)
}
fn mul(a: C64, b: C64) -> C64 {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}
fn conj(a: C64) -> C64 {
    (a.0, -a.1)
}
fn scale(a: C64, s: f64) -> C64 {
    (a.0 * s, a.1 * s)
}
fn abs(a: C64) -> f64 {
    a.0.hypot(a.1)
}
fn div(a: C64, b: C64) -> C64 {
    // Smith's division on operands scaled by a power of two near |b|, so that neither the denominator's sum
    // overflows nor its scale is lost
    let m = b.0.abs().max(b.1.abs());
    if m == 0.0 || !m.is_finite() {
        return (a.0 / m, a.1 / m);
    }
    let e = 2f64.powi((m.log2().floor() as i32).clamp(-1022, 1023)); // a normal power of two for every finite nonzero m
    let (a, b) = ((a.0 / e, a.1 / e), (b.0 / e, b.1 / e));
    if b.0.abs() >= b.1.abs() {
        let r = b.1 / b.0;
        let d = b.0 + b.1 * r;
        ((a.0 + a.1 * r) / d, (a.1 - a.0 * r) / d)
    } else {
        let r = b.0 / b.1;
        let d = b.0 * r + b.1;
        ((a.0 * r + a.1) / d, (a.1 * r - a.0) / d)
    }
}
fn csqrt(a: C64) -> C64 {
    let r = abs(a);
    let re = ((r + a.0) / 2.0).max(0.0).sqrt();
    let im = ((r - a.0) / 2.0).max(0.0).sqrt();
    (re, if a.1 < 0.0 { -im } else { im })
}
fn dot(a: &[C64], b: &[C64]) -> C64 {
    // a^H b
    a.iter().zip(b).fold((0.0, 0.0), |s, (x, y)| add(s, mul(conj(*x), *y)))
}
fn norm(a: &[C64]) -> f64 {
    // scaled by the largest modulus, so that neither tiny nor huge entries underflow or overflow; a NaN entry gives
    // NaN (f64::max would drop it)
    let mut m = 0.0f64;
    for x in a {
        let v = abs(*x);
        if v.is_nan() {
            return f64::NAN;
        }
        m = m.max(v);
    }
    if m == 0.0 || !m.is_finite() {
        return m;
    }
    m * a
        .iter()
        .map(|x| (x.0 / m).powi(2) + (x.1 / m).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// the start of a polish: u = x0 / |x0| and x = x0 / (u^H x0); a zero or non-finite x0 is refused
fn start(x0: &[C64]) -> Result<(Vec<C64>, Vec<C64>), String> {
    // divided by its largest modulus first, so that the norm of a finite start neither overflows nor underflows
    let m = norm_max(x0);
    if m == 0.0 || !m.is_finite() {
        return Err("eig: the start vector is zero or not finite".into());
    }
    let y: Vec<C64> = x0.iter().map(|v| (v.0 / m, v.1 / m)).collect();
    let nu = norm(&y);
    let u: Vec<C64> = y.iter().map(|v| (v.0 / nu, v.1 / nu)).collect();
    let ux = dot(&u, &u);
    Ok((u.clone(), u.iter().map(|v| div(*v, ux)).collect()))
}

/// the largest modulus, NaN if an entry is NaN
fn norm_max(a: &[C64]) -> f64 {
    a.iter().map(|v| abs(*v)).fold(
        0.0f64,
        |m, v| if v.is_nan() || m.is_nan() { f64::NAN } else { m.max(v) },
    )
}

/// a QR factorization of the n x p matrix a (column-major) by modified Gram-Schmidt, each column orthogonalized
/// twice: (Q n x p, R p x p upper triangular)
fn qr_mgs(a: &[C64], n: usize, p: usize) -> (Vec<C64>, Vec<C64>) {
    let mut q = a.to_vec();
    let mut r = vec![(0.0, 0.0); p * p];
    for j in 0..p {
        for _pass in 0..2 {
            for i in 0..j {
                let h = dot(&q[i * n..(i + 1) * n], &q[j * n..(j + 1) * n]);
                r[j * p + i] = add(r[j * p + i], h);
                for k in 0..n {
                    let v = mul(h, q[i * n + k]);
                    q[j * n + k] = sub(q[j * n + k], v);
                }
            }
        }
        let nj = norm(&q[j * n..(j + 1) * n]);
        r[j * p + j] = (nj, 0.0);
        if nj > 0.0 {
            for k in 0..n {
                q[j * n + k] = scale(q[j * n + k], 1.0 / nj);
            }
        }
    }
    (q, r)
}

/// the SVD of a p x p matrix by the one-sided Jacobi method (Hestenes): (U, s, V) with a = U diag(s) V^H, s descending
fn svd_jacobi(a: &[C64], p: usize) -> (Vec<C64>, Vec<f64>, Vec<C64>) {
    // scaled to entries of order one by a power of two, so that the products of squared column norms stay finite;
    // the singular values are scaled back
    let am = a.iter().map(|x| abs(*x)).fold(0.0, f64::max);
    let sc = if am > 0.0 && am.is_finite() {
        2f64.powi((am.log2().floor() as i32).clamp(-1022, 1023))
    } else {
        1.0
    };
    let mut w: Vec<C64> = a.iter().map(|x| (x.0 / sc, x.1 / sc)).collect();
    let mut v = vec![(0.0, 0.0); p * p];
    for i in 0..p {
        v[i * p + i] = (1.0, 0.0);
    }
    for _sweep in 0..60 {
        let mut off = 0.0f64;
        for i in 0..p {
            for j in i + 1..p {
                let al = norm(&w[i * p..(i + 1) * p]).powi(2);
                let be = norm(&w[j * p..(j + 1) * p]).powi(2);
                let ga = dot(&w[i * p..(i + 1) * p], &w[j * p..(j + 1) * p]);
                let g = abs(ga);
                if g == 0.0 || g <= 1e-15 * (al * be).sqrt() {
                    continue;
                }
                off = off.max(g / (al * be).sqrt());
                let ph = scale(conj(ga), 1.0 / g); // column j times e^(-i phi): a_i^H a_j' = |gamma|
                let zeta = (be - al) / (2.0 * g);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let t = if zeta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for m in [&mut w, &mut v] {
                    for k in 0..p {
                        let x = m[i * p + k];
                        let y = mul(m[j * p + k], ph);
                        m[i * p + k] = sub(scale(x, c), scale(y, s));
                        m[j * p + k] = add(scale(x, s), scale(y, c));
                    }
                }
            }
        }
        if off <= 1e-15 {
            break;
        }
    }
    let mut s: Vec<f64> = (0..p).map(|j| norm(&w[j * p..(j + 1) * p])).collect();
    let mut order: Vec<usize> = (0..p).collect();
    order.sort_by(|&a, &b| s[b].partial_cmp(&s[a]).unwrap());
    let mut u = vec![(0.0, 0.0); p * p];
    let mut vv = vec![(0.0, 0.0); p * p];
    for (jn, &jo) in order.iter().enumerate() {
        for k in 0..p {
            u[jn * p + k] = if s[jo] > 0.0 {
                scale(w[jo * p + k], 1.0 / s[jo])
            } else {
                (0.0, 0.0)
            };
            vv[jn * p + k] = v[jo * p + k];
        }
    }
    s = order.iter().map(|&j| s[j] * sc).collect();
    (u, s, vv)
}

/// the eigenvalues and eigenvectors of a k x k matrix: a Householder reduction to Hessenberg form, the shifted QR
/// iteration (Wilkinson's shift, Givens rotations) to the Schur form T = Z^H B Z, and back substitution in T
fn eig_small(b: &[C64], k: usize) -> Result<(Vec<C64>, Vec<C64>), String> {
    // scaled to entries of order one by a power of two (the eigenvalues scale back, the eigenvectors do not move),
    // so that the rotations' and the shift's squares neither underflow nor overflow
    let bmax = b.iter().map(|x| abs(*x)).fold(0.0, f64::max);
    let sc = if bmax > 0.0 && bmax.is_finite() {
        2f64.powi((bmax.log2().floor() as i32).clamp(-1022, 1023))
    } else {
        1.0
    };
    let mut h: Vec<C64> = b.iter().map(|x| (x.0 / sc, x.1 / sc)).collect();
    let mut z = vec![(0.0, 0.0); k * k];
    for i in 0..k {
        z[i * k + i] = (1.0, 0.0);
    }
    let at = |i: usize, j: usize| j * k + i;
    // Hessenberg
    for c in 0..k.saturating_sub(2) {
        let x: Vec<C64> = (c + 1..k).map(|i| h[at(i, c)]).collect();
        let nx = norm(&x);
        if nx == 0.0 {
            continue;
        }
        let ph = if abs(x[0]) > 0.0 {
            scale(x[0], 1.0 / abs(x[0]))
        } else {
            (1.0, 0.0)
        };
        let mut v = x.clone();
        v[0] = add(v[0], scale(ph, nx));
        let nv2 = norm(&v).powi(2);
        // H <- (I - 2 v v^H / nv2) H (rows c+1..), then H <- H (I - 2 v v^H / nv2) (columns c+1..), Z <- Z P
        for j in 0..k {
            let s = (c + 1..k).fold((0.0, 0.0), |s, i| add(s, mul(conj(v[i - c - 1]), h[at(i, j)])));
            let f = scale(s, 2.0 / nv2);
            for i in c + 1..k {
                h[at(i, j)] = sub(h[at(i, j)], mul(v[i - c - 1], f));
            }
        }
        for m in [&mut h, &mut z] {
            for i in 0..k {
                let s = (c + 1..k).fold((0.0, 0.0), |s, j| add(s, mul(m[at(i, j)], v[j - c - 1])));
                let f = scale(s, 2.0 / nv2);
                for j in c + 1..k {
                    m[at(i, j)] = sub(m[at(i, j)], mul(f, conj(v[j - c - 1])));
                }
            }
        }
        for i in c + 2..k {
            h[at(i, c)] = (0.0, 0.0);
        }
    }
    // shifted QR on the active window [lo, hi]
    let eps = f64::EPSILON;
    let mut hi = k;
    let mut iter = 0usize;
    let mut since = 0usize;
    while hi > 1 {
        let mut lo = hi - 1;
        while lo > 0 {
            let sub_ = abs(h[at(lo, lo - 1)]);
            if sub_ <= eps * (abs(h[at(lo, lo)]) + abs(h[at(lo - 1, lo - 1)])) {
                h[at(lo, lo - 1)] = (0.0, 0.0);
                break;
            }
            lo -= 1;
        }
        if lo == hi - 1 {
            hi -= 1;
            since = 0;
            continue;
        }
        iter += 1;
        since += 1;
        if iter > 100 * k {
            return Err("eig_small: the QR iteration did not converge".into());
        }
        // Wilkinson's shift from the trailing 2 x 2 of the window
        let (a, bb, c, d) = (
            h[at(hi - 2, hi - 2)],
            h[at(hi - 2, hi - 1)],
            h[at(hi - 1, hi - 2)],
            h[at(hi - 1, hi - 1)],
        );
        let tr = add(a, d);
        let det = sub(mul(a, d), mul(bb, c));
        let disc = csqrt(sub(mul(scale(tr, 0.5), scale(tr, 0.5)), det));
        let l1 = add(scale(tr, 0.5), disc);
        let l2 = sub(scale(tr, 0.5), disc);
        let mut mu = if abs(sub(l1, d)) < abs(sub(l2, d)) { l1 } else { l2 };
        if since % 11 == 10 {
            mu = add(d, (abs(h[at(hi - 1, hi - 2)]), 0.0)); // exceptional shift
        }
        // QR step on the window by Givens rotations, applied to the whole matrix and to Z
        let mut x = sub(h[at(lo, lo)], mu);
        let mut y = h[at(lo + 1, lo)];
        for i in lo..hi - 1 {
            let r = (abs(x).powi(2) + abs(y).powi(2)).sqrt();
            let (cs, sn) = if r == 0.0 {
                ((1.0, 0.0), (0.0, 0.0))
            } else {
                (scale(x, 1.0 / r), scale(y, 1.0 / r))
            };
            // G = [[conj(cs), conj(sn)], [-sn, cs]] on rows i, i+1
            for j in i.saturating_sub(1)..k {
                let p = h[at(i, j)];
                let q = h[at(i + 1, j)];
                h[at(i, j)] = add(mul(conj(cs), p), mul(conj(sn), q));
                h[at(i + 1, j)] = sub(mul(cs, q), mul(sn, p));
            }
            // G^H on columns i, i+1: of H down to its Hessenberg reach, of Z on every row
            let rmax = (i + 2).min(hi - 1);
            for (m, rows) in [(&mut h, rmax), (&mut z, k - 1)] {
                for row in 0..=rows {
                    let p = m[at(row, i)];
                    let q = m[at(row, i + 1)];
                    m[at(row, i)] = add(mul(p, cs), mul(q, sn));
                    m[at(row, i + 1)] = sub(mul(q, conj(cs)), mul(p, conj(sn)));
                }
            }
            if i + 2 < hi {
                x = h[at(i + 1, i)];
                y = h[at(i + 2, i)];
            }
        }
    }
    // eigenvectors of the triangular T, then x = Z y
    let ev: Vec<C64> = (0..k).map(|i| h[at(i, i)]).collect(); // in the scaled matrix
    let tn = h.iter().map(|x| abs(*x)).fold(0.0, f64::max).max(f64::MIN_POSITIVE);
    let mut vecs = vec![(0.0, 0.0); k * k];
    for j in 0..k {
        let mut y = vec![(0.0, 0.0); k];
        y[j] = (1.0, 0.0);
        for i in (0..j).rev() {
            let s = (i + 1..=j).fold((0.0, 0.0), |s, m| add(s, mul(h[at(i, m)], y[m])));
            let mut dd = sub(h[at(i, i)], ev[j]);
            if abs(dd) < eps * tn {
                dd = (eps * tn, 0.0);
            }
            y[i] = div(scale(s, -1.0), dd);
        }
        let mut xv = vec![(0.0, 0.0); k];
        for (i, xi) in xv.iter_mut().enumerate() {
            *xi = (0..=j).fold((0.0, 0.0), |s, m| add(s, mul(z[at(i, m)], y[m])));
        }
        let nx = norm(&xv);
        for i in 0..k {
            vecs[j * k + i] = scale(xv[i], 1.0 / nx);
        }
    }
    Ok((ev.into_iter().map(|e| (e.0 * sc, e.1 * sc)).collect(), vecs))
}

/// The settings of [`beyn`]
#[derive(Clone, Copy, Debug)]
pub struct BeynOpts {
    /// the trapezoid rule's points on the circle (even)
    pub n_points: usize,
    /// the probe columns p (at least the number of eigenvalues inside)
    pub probes: usize,
    /// the seed of the probes (normal entries)
    pub seed: u64,
    /// a singular value of A_0 below rank_rel s_0 does not count
    pub rank_rel: f64,
    /// nor one below abs_tol N max_j |X_j|, the largest term of the trapezoid sum
    pub abs_tol: f64,
}

impl Default for BeynOpts {
    fn default() -> Self {
        BeynOpts {
            n_points: 32,
            probes: 12,
            seed: 7,
            rank_rel: 1e-9,
            abs_tol: 1e-10,
        }
    }
}

/// What [`beyn`] found
#[derive(Clone, Debug)]
pub struct BeynReport {
    /// the eigenvalues of the reduced matrix inside the circle
    pub eigenvalues: Vec<C64>,
    /// their eigenvectors (unit norm), each of length n
    pub vectors: Vec<Vec<C64>>,
    /// the singular values of A_0, descending
    pub singular_values: Vec<f64>,
    /// the rank of A_0 (the reduced matrix's order: eigenvalues inside and outside)
    pub rank: usize,
    /// the rank reached the probes' number: there may be more eigenvalues inside than probes
    pub saturated: bool,
    /// the eigenvalues from the rule on every other point, inside the circle
    pub half: Vec<C64>,
    /// the reduced matrix's eigenvalues that fall outside the circle, rejected by the contour filter: candidates seen
    /// through the quadrature's leakage, which may be eigenvalues of T outside the circle but are not resolved by
    /// this contour
    pub outside: Vec<C64>,
    /// the number of solves
    pub solves: usize,
}

impl BeynReport {
    /// the distance from eigenvalue i to the nearest one of the rule on every other point (an error estimate)
    pub fn half_diff(&self, i: usize) -> f64 {
        self.half
            .iter()
            .map(|h| abs(sub(self.eigenvalues[i], *h)))
            .fold(f64::INFINITY, f64::min)
    }
}

fn normals(n: usize, seed: u64) -> Vec<f64> {
    // xorshift64* and Box-Muller: the same probes on every machine
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut u = || {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| (-2.0 * u().ln()).sqrt() * (std::f64::consts::TAU * u()).cos())
        .collect()
}

/// the reduced problem's eigenvalues, their eigenvectors and the singular values of A_0
type Reduced = (Vec<C64>, Vec<Vec<C64>>, Vec<f64>);

fn reduce(a0: &[C64], a1: &[C64], n: usize, p: usize, floor: f64, rank_rel: f64) -> Result<Reduced, String> {
    let (q, r) = qr_mgs(a0, n, p);
    let (ur, s, vr) = svd_jacobi(&r, p);
    let k = if s[0] > 0.0 {
        s.iter().filter(|&&v| v > (rank_rel * s[0]).max(floor)).count()
    } else {
        0
    };
    if k == 0 {
        return Ok((vec![], vec![], s));
    }
    // U_0 = Q U_R (n x k), B = U_0^H A_1 V_R[:, :k] diag(1 / s)
    let mut u0 = vec![(0.0, 0.0); n * k];
    for j in 0..k {
        for m in 0..p {
            let f = ur[j * p + m];
            for i in 0..n {
                u0[j * n + i] = add(u0[j * n + i], mul(q[m * n + i], f));
            }
        }
    }
    let mut a1v = vec![(0.0, 0.0); n * k];
    for j in 0..k {
        for m in 0..p {
            let f = vr[j * p + m];
            for i in 0..n {
                a1v[j * n + i] = add(a1v[j * n + i], mul(a1[m * n + i], f));
            }
        }
    }
    let mut bm = vec![(0.0, 0.0); k * k];
    for j in 0..k {
        for i in 0..k {
            bm[j * k + i] = scale(dot(&u0[i * n..(i + 1) * n], &a1v[j * n..(j + 1) * n]), 1.0 / s[j]);
        }
    }
    let (ev, y) = eig_small(&bm, k)?;
    let mut vecs = Vec::with_capacity(k);
    for j in 0..k {
        let mut x = vec![(0.0, 0.0); n];
        for m in 0..k {
            let f = y[j * k + m];
            for i in 0..n {
                x[i] = add(x[i], mul(u0[m * n + i], f));
            }
        }
        let nx = norm(&x);
        vecs.push(x.into_iter().map(|v| scale(v, 1.0 / nx)).collect());
    }
    Ok((ev, vecs, s))
}

/// The eigenvalues of T inside |z - c| = r by Beyn's method (module docs)
pub fn beyn<T: Nep>(t: &T, c: C64, r: f64, opts: &BeynOpts) -> Result<BeynReport, String> {
    let n = t.n();
    let p = opts.probes;
    let nn = opts.n_points;
    if nn < 4 || nn % 2 == 1 {
        return Err("beyn: n_points must be even and at least 4".into());
    }
    if p == 0 {
        return Err("beyn: at least one probe".into());
    }
    if r.is_nan() || r <= 0.0 || r.is_infinite() || !c.0.is_finite() || !c.1.is_finite() {
        return Err("beyn: the circle needs a finite centre and a finite positive radius".into());
    }
    let v: Vec<C64> = normals(n * p, opts.seed).into_iter().map(|x| (x, 0.0)).collect();
    let half = t.real() && c.1 == 0.0;
    let mut a = vec![vec![(0.0, 0.0); n * p]; 4];
    let mut xmax = 0.0f64;
    let mut solves = 0;
    let pts = if half { nn / 2 } else { nn };
    for j in 0..pts {
        let th = std::f64::consts::TAU * (j as f64 + 0.5) / nn as f64;
        let e = (th.cos(), th.sin());
        let z = add(c, scale(e, r));
        let w = scale(e, r / nn as f64);
        let x = t.solve(z, &v, p)?;
        solves += 1;
        if x.len() != n * p {
            return Err("beyn: the solve returned the wrong size".into());
        }
        let wx: Vec<C64> = x.iter().map(|xi| mul(w, *xi)).collect();
        xmax = xmax.max(norm(&wx));
        for (i, wxi) in wx.iter().enumerate() {
            let t1 = mul(e, *wxi); // the first moment in the circle's coordinate (z - c) / r
            let (d0, d1) = if half {
                ((2.0 * wxi.0, 0.0), (2.0 * t1.0, 0.0))
            } else {
                (*wxi, t1)
            };
            a[0][i] = add(a[0][i], d0);
            a[1][i] = add(a[1][i], d1);
            // the rule on every other point: point j if j is even; in a real family the conjugate point nn - 1 - j
            // stands for itself, and it is even when j is odd
            let (c0, c1) = if !half || j % 2 == 0 {
                (*wxi, t1)
            } else {
                (conj(*wxi), conj(t1))
            };
            if j % 2 == 0 || half {
                a[2][i] = add(a[2][i], scale(c0, 2.0));
                a[3][i] = add(a[3][i], scale(c1, 2.0));
            }
        }
    }
    let floor = opts.abs_tol * nn as f64 * xmax;
    let (mu, vecs, s) = reduce(&a[0], &a[1], n, p, floor, opts.rank_rel)?;
    let (muh, _, _) = reduce(&a[2], &a[3], n, p, floor, opts.rank_rel)?;
    let back = |m: C64| add(c, scale(m, r)); // lambda = c + r mu
    let ev: Vec<C64> = mu.into_iter().map(back).collect();
    let evh: Vec<C64> = muh.into_iter().map(back).collect();
    let rank = ev.len();
    let inside = |z: &C64| abs(sub(*z, c)) < r;
    let (mut eigenvalues, mut vectors, mut outside) = (vec![], vec![], vec![]);
    for (e, x) in ev.into_iter().zip(vecs) {
        if inside(&e) {
            eigenvalues.push(e);
            vectors.push(x);
        } else {
            outside.push(e);
        }
    }
    Ok(BeynReport {
        eigenvalues,
        vectors,
        singular_values: s,
        rank,
        saturated: rank >= p,
        half: evh.into_iter().filter(inside).collect(),
        outside,
        solves,
    })
}

/// The settings of a polish ([`newton`], [`rii`])
#[derive(Clone, Copy, Debug)]
pub struct PolishOpts {
    /// a step below tol max(1, |lambda|) converges
    pub tol: f64,
    /// a step below stall max(1, |lambda|) that no longer halves after three steps converges (rounding-limited)
    pub stall: f64,
    /// the most steps
    pub max_iter: usize,
    /// a converged pair also needs |T(lambda) x| / |x| at most res_tol times T's scale at lambda, |T w| / |w| +
    /// max(1, |lambda|) |T' w| / |w| for a fixed probe w (a scale-aware residual: a step rule alone can be met by a
    /// pair that is not an eigenpair)
    pub res_tol: f64,
}

impl Default for PolishOpts {
    fn default() -> Self {
        PolishOpts {
            tol: 1e-13,
            stall: 1e-8,
            max_iter: 30,
            res_tol: 1e-8,
        }
    }
}

/// A polished eigenpair
#[derive(Clone, Debug)]
pub struct EigPair {
    /// the eigenvalue
    pub lambda: C64,
    /// the eigenvector, normalized by u^H x = 1 (u the start vector over its norm)
    pub x: Vec<C64>,
    /// the steps taken
    pub iterations: usize,
    /// the last step |d lambda|
    pub last_step: f64,
    /// whether a stop rule was met
    pub converged: bool,
    /// |T(lambda) x| / |x|
    pub residual: f64,
    /// the residual over T's scale at lambda (see [`PolishOpts::res_tol`]): the scale-aware residual convergence needs
    pub rel_residual: f64,
}

fn stop(it: usize, dl: f64, dl0: f64, lam: C64, o: &PolishOpts) -> bool {
    let s = 1f64.max(abs(lam));
    dl < o.tol * s || (it >= 3 && dl >= 0.5 * dl0 && dl < o.stall * s)
}

fn finish<T: Nep>(
    t: &T,
    lam: C64,
    x: Vec<C64>,
    it: usize,
    dl: f64,
    conv: bool,
    o: &PolishOpts,
) -> Result<EigPair, String> {
    let r = norm(&t.apply(lam, &x)?) / norm(&x);
    let w: Vec<C64> = normals(x.len(), 101).into_iter().map(|v| (v, 0.0)).collect();
    // T's scale at lambda from a fixed probe: |T w| alone vanishes with T when w is parallel to x (n = 1), so the
    // derivative's term, max(1, |lambda|) |T' w|, is added (as |A| + |lambda| |B| for a pencil A - lambda B)
    let nw = norm(&w);
    let scale_t = norm(&t.apply(lam, &w)?) / nw + 1f64.max(abs(lam)) * norm(&t.apply_deriv(lam, &w)?) / nw;
    let rel = r / scale_t;
    Ok(EigPair {
        lambda: lam,
        x,
        iterations: it,
        last_step: dl,
        converged: conv && rel <= o.res_tol,
        residual: r,
        rel_residual: rel,
    })
}

/// Newton's method on the bordered system from (lambda0, x0) (module docs)
pub fn newton<T: Nep>(t: &T, lambda0: C64, x0: &[C64], o: &PolishOpts) -> Result<EigPair, String> {
    let (u, mut x) = start(x0)?;
    let mut lam = lambda0;
    let mut dl = f64::INFINITY;
    for it in 0..o.max_iter {
        let d = t.apply_deriv(lam, &x)?;
        let z = t.solve(lam, &d, 1)?;
        let uz = dot(&u, &z);
        if abs(uz) == 0.0 || !uz.0.is_finite() || !uz.1.is_finite() {
            return finish(t, lam, x, it, dl, false, o);
        }
        let step = div((1.0, 0.0), uz);
        if !step.0.is_finite() || !step.1.is_finite() {
            return finish(t, lam, x, it, dl, false, o);
        }
        let trial = sub(lam, step);
        if !trial.0.is_finite() || !trial.1.is_finite() {
            return finish(t, lam, x, it, dl, false, o); // the last finite pair, unconverged
        }
        lam = trial;
        x = z.iter().map(|v| div(*v, uz)).collect();
        let dl0 = dl;
        dl = abs(step);
        if stop(it, dl, dl0, lam, o) {
            return finish(t, lam, x, it + 1, dl, true, o);
        }
    }
    finish(t, lam, x, o.max_iter, dl, false, o)
}

/// Residual inverse iteration from (lambda0, x0), the shift fixed at lambda0 (module docs)
pub fn rii<T: Nep>(t: &T, lambda0: C64, x0: &[C64], o: &PolishOpts) -> Result<EigPair, String> {
    let s = lambda0;
    let (u, mut x) = start(x0)?;
    let mut lam = lambda0;
    let mut dl = f64::INFINITY;
    for it in 0..o.max_iter {
        let l0 = lam;
        // the scalar equation u^H T(s)^-1 T(lam) x = 0 by Newton's method; its budget must end at its own stop
        // rule (a step below 1e-3 tol, or at the rounding level), else the pair is not converged
        let mut solved = false;
        for _ in 0..8 {
            let g = dot(&u, &t.solve(s, &t.apply(lam, &x)?, 1)?);
            let gp = dot(&u, &t.solve(s, &t.apply_deriv(lam, &x)?, 1)?);
            if abs(gp) == 0.0 || !gp.0.is_finite() || !gp.1.is_finite() {
                if abs(g) == 0.0 {
                    solved = true; // no scalar update needed
                    break;
                }
                return finish(t, l0, x, it, dl, false, o);
            }
            let d = div(g, gp);
            let trial = sub(lam, d);
            if !trial.0.is_finite() || !trial.1.is_finite() {
                return finish(t, l0, x, it, dl, false, o);
            }
            lam = trial;
            if abs(d) <= (1e-3 * o.tol).max(64.0 * f64::EPSILON) * 1f64.max(abs(lam)) {
                solved = true;
                break;
            }
        }
        if !solved {
            return finish(t, l0, x, it, dl, false, o);
        }
        let corr = t.solve(s, &t.apply(lam, &x)?, 1)?;
        let xn: Vec<C64> = x.iter().zip(&corr).map(|(a, b)| sub(*a, *b)).collect();
        let ux = dot(&u, &xn);
        if abs(ux) == 0.0 || !ux.0.is_finite() || !ux.1.is_finite() {
            return finish(t, l0, x, it, dl, false, o);
        }
        x = xn.iter().map(|v| div(*v, ux)).collect();
        let dl0 = dl;
        dl = abs(sub(lam, l0));
        if !lam.0.is_finite() || !lam.1.is_finite() {
            return finish(t, lam, x, it + 1, dl, false, o);
        }
        if stop(it, dl, dl0, lam, o) {
            return finish(t, lam, x, it + 1, dl, true, o);
        }
    }
    finish(t, lam, x, o.max_iter, dl, false, o)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Q R = a and Q^H Q = I, each to tol
    fn qr_ok(a: &[C64], q: &[C64], r: &[C64], n: usize, p: usize, tol: f64) -> bool {
        let rec = (0..p).all(|j| {
            (0..n).all(|i| {
                let s = (0..p).fold((0.0, 0.0), |s, m| add(s, mul(q[m * n + i], r[j * p + m])));
                abs(sub(s, a[j * n + i])) < tol
            })
        });
        let orth = (0..p).all(|i| {
            (0..p).all(|j| {
                let d = dot(&q[i * n..(i + 1) * n], &q[j * n..(j + 1) * n]);
                abs(sub(d, (if i == j { 1.0 } else { 0.0 }, 0.0))) < tol
            })
        });
        rec && orth
    }

    /// every planted singular value found to tol s_0 + 1e-12 s_k
    fn sv_ok(s: &[f64], planted: &[f64]) -> bool {
        s.len() == planted.len()
            && planted
                .iter()
                .zip(s)
                .all(|(t, v)| (v - t).abs() <= 1e-14 * planted[0] + 1e-12 * t)
    }

    /// every planted eigenvalue within tol of a computed one
    fn eig_ok(ev: &[C64], planted: &[C64], tol: f64) -> bool {
        planted.iter().all(|m| ev.iter().any(|e| abs(sub(*e, *m)) < tol))
    }

    /// The kernels against planted factors, each check with a control that feeds it a wrong result: QR reproduces a
    /// with Q^H Q = I to 1e-14 (control: Q = a, R = I reconstructs a but is not orthonormal); the SVD reproduces a
    /// planted spectrum (1, 1e-3, 1e-8) to 1e-14 of s_0 plus 1e-12 relative (control: the smallest off by 1e-13,
    /// ten times the bar); the eigenvalues of a planted Q diag(mu) Q^H to 1e-12, and of it scaled by 1e-200 to
    /// 1e-212 (control: one eigenvalue moved by 1e-9).
    #[test]
    fn kernels_reproduce_planted_factors() {
        let p = 3;
        let g: Vec<f64> = normals(2 * p * p, 3);
        let a: Vec<C64> = (0..p * p).map(|i| (g[2 * i], g[2 * i + 1])).collect();
        let (q, r) = qr_mgs(&a, p, p);
        assert!(qr_ok(&a, &q, &r, p, p, 1e-14));
        let mut eye = vec![(0.0, 0.0); p * p];
        for i in 0..p {
            eye[i * p + i] = (1.0, 0.0);
        }
        assert!(!qr_ok(&a, &a, &eye, p, p, 1e-14), "the QR control did not fire");
        let (q2, _) = qr_mgs(&a.iter().map(|x| (x.1, -x.0)).collect::<Vec<_>>(), p, p);
        let sv = [1.0, 1e-3, 1e-8];
        let mut m = vec![(0.0, 0.0); p * p];
        for j in 0..p {
            for i in 0..p {
                m[j * p + i] = (0..p).fold((0.0, 0.0), |s, k| {
                    add(s, scale(mul(q[k * p + i], conj(q2[k * p + j])), sv[k]))
                });
            }
        }
        let (_, s, _) = svd_jacobi(&m, p);
        assert!(sv_ok(&s, &sv), "{s:?}");
        // R = [[1e80, 1e80], [0, 1e70]]: its squared column norms' product overflows unscaled; sigma_1 = sqrt(2) 1e80,
        // sigma_2 = 1e150 / sigma_1, each to 1e-12 relative
        let rr = [(1e80, 0.0), (0.0, 0.0), (1e80, 0.0), (1e70, 0.0)];
        let (_, s2, _) = svd_jacobi(&rr, 2);
        let s1 = 2f64.sqrt() * 1e80;
        assert!(
            (s2[0] / s1 - 1.0).abs() < 1e-12 && (s2[1] / (1e150 / s1) - 1.0).abs() < 1e-12,
            "{s2:?}"
        );
        let mut sbad = s.clone();
        sbad[2] += 1e-13; // ten times the bar at s_2
        assert!(!sv_ok(&sbad, &sv), "the SVD control did not fire");
        assert!(!sv_ok(&s[..2], &sv), "the truncated-spectrum control did not fire");
        let mu = [(0.5, 0.25), (-1.0, 0.0), (2.0, -1.0)];
        let mut bm = vec![(0.0, 0.0); p * p];
        for j in 0..p {
            for i in 0..p {
                bm[j * p + i] = (0..p).fold((0.0, 0.0), |s, k| {
                    add(s, mul(mul(q[k * p + i], mu[k]), conj(q[k * p + j])))
                });
            }
        }
        let (ev, _) = eig_small(&bm, p).unwrap();
        assert!(eig_ok(&ev, &mu, 1e-12), "{ev:?}");
        // the same matrix scaled by 1e-200 (its shift's and rotations' squares would underflow unscaled)
        let tiny: Vec<C64> = bm.iter().map(|x| scale(*x, 1e-200)).collect();
        let mu_t: Vec<C64> = mu.iter().map(|x| scale(*x, 1e-200)).collect();
        let (evt, _) = eig_small(&tiny, p).unwrap();
        assert!(eig_ok(&evt, &mu_t, 1e-212), "{evt:?}");
        let mut evbad = ev.clone();
        evbad[0] = add(evbad[0], (1e-9, 0.0));
        assert!(!eig_ok(&evbad, &mu, 1e-12), "the eigenvalue control did not fire");
    }
}
