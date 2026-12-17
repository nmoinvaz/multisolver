//! Limits of sequences: the value a sequence tends to, from its first terms, closer than the terms themselves come.
//! Four transforms, in the precision P:
//!
//! * [`neville`]: Richardson's extrapolation to t = 0 of values f(t_i) = L + a_1 t_i + a_2 t_i^2 + ..., by the
//!   Neville-Aitken scheme on the polynomials through the points, t the caller's variable (h^omega for a step h);
//! * [`rational`]: the same data extrapolated by diagonal rational functions (Bulirsch and Stoer, Numer. Math. 8
//!   (1966) 1), which also follows a function with a pole near t = 0;
//! * [`wynn`]: Wynn's epsilon algorithm (Math. Tables Aids Comput. 10 (1956) 91), Shanks's transform of a sequence,
//!   exact on a limit plus geometric terms;
//! * [`levin`]: Levin's transforms of partial sums (Int. J. Comput. Math. B 3 (1973) 371; Weniger, Comput. Phys. Rep.
//!   10 (1989) 189), which also accelerate the logarithmic convergence of sum 1 / k^2, where the epsilon algorithm
//!   does not.
//!
//! Two helpers read the data first: [`leading_exponent`], the exponent p of the leading correction of L + a h^p from
//! three points at a time, which checks the omega `neville` and `rational` assume, and [`poly_limit`], the
//! least-squares polynomial in t through more points than its degree needs, for data with noise.
//!
//! Each transform returns its estimates in order, one per added term; [`settle`] picks the one whose change from the
//! one before is smallest, the usual choice where rounding or noise grows with the order.
use crate::gcr::recip;
use crate::real::{exp, ilog2, ln, pow2};
use multidouble::dd::DD;
use multidouble::precision::Precision;
use multidouble::simd::Native;

/// NaN in P
fn nan<P: Precision<Native>>() -> P::Scalar {
    P::from_dd(DD::from_f64(f64::NAN))
}

/// x in P from an f64
fn of<P: Precision<Native>>(x: f64) -> P::Scalar {
    P::from_dd(DD::from_f64(x))
}

/// |x| rounded to f64
fn mag<P: Precision<Native>>(x: P::Scalar) -> f64 {
    P::to_dd(x).hi.abs()
}

/// ln(a / b) for a, b > 0: of the quotient, accurate for nearby a and b, or the difference of the logarithms where
/// the quotient overflows or underflows
fn ln_ratio(a: f64, b: f64) -> f64 {
    let q = a / b;
    if q.is_finite() && q >= f64::MIN_POSITIVE {
        ln(q)
    } else {
        ln(a) - ln(b)
    }
}

/// x^k in P by squaring
fn powi<P: Precision<Native>>(mut x: P::Scalar, mut k: usize) -> P::Scalar {
    let mut r = P::ONE;
    while k > 0 {
        if k & 1 == 1 {
            r = r * x;
        }
        x = x * x;
        k >>= 1;
    }
    r
}

/// sqrt(a) in P for a >= 0, by Newton's iteration on 1 / sqrt(a) from the f64 root
fn sqrt<P: Precision<Native>>(a: P::Scalar) -> P::Scalar {
    let hi = P::to_dd(a).hi;
    if hi <= 0.0 || !hi.is_finite() {
        return of::<P>(hi.sqrt());
    }
    let mut y = of::<P>(1.0 / hi.sqrt());
    let half = of::<P>(0.5);
    for _ in 0..P::PARTS.trailing_zeros() as usize + 1 {
        y = y + y * (P::ONE - a * y * y) * half;
    }
    a * y
}

/// The estimates of f(0) from the polynomials through (t_0, f_0), ..., (t_k, f_k), k = 0..n: Richardson's
/// extrapolation, exact from k = d on for a polynomial of degree d in t. The t_i must be distinct and nonzero;
/// ordered from far to near 0, estimate k uses the k + 1 farthest points.
pub fn neville<P: Precision<Native>>(t: &[P::Scalar], f: &[P::Scalar]) -> Vec<P::Scalar> {
    assert_eq!(t.len(), f.len(), "neville: one value per point");
    let mut prev: Vec<P::Scalar> = Vec::new();
    let mut out = Vec::with_capacity(f.len());
    for i in 0..f.len() {
        // row[k] is the value at 0 of the polynomial through points i - k..=i
        let mut row = Vec::with_capacity(i + 1);
        row.push(f[i]);
        for k in 1..=i {
            let d = row[k - 1] - prev[k - 1];
            row.push(row[k - 1] + d * t[i] * recip::<P>(t[i - k] - t[i]));
        }
        out.push(row[i]);
        prev = row;
    }
    out
}

/// The estimates of f(0) from the diagonal rational functions through (t_0, f_0), ..., (t_k, f_k), k = 0..n, by
/// Bulirsch and Stoer's recursion: exact from k = 2 m on for a rational function of degrees m over m in t. The t_i
/// must be distinct and nonzero, ordered as for [`neville`]. An entry whose recursion divides by zero is NaN, and so
/// are the entries built on it.
pub fn rational<P: Precision<Native>>(t: &[P::Scalar], f: &[P::Scalar]) -> Vec<P::Scalar> {
    assert_eq!(t.len(), f.len(), "rational: one value per point");
    let mut prev: Vec<P::Scalar> = Vec::new();
    let mut out = Vec::with_capacity(f.len());
    for i in 0..f.len() {
        // row[k] is the rational function's value at 0 through points i - k..=i; entry -1 of each row is 0
        let mut row = Vec::with_capacity(i + 1);
        row.push(f[i]);
        for k in 1..=i {
            let inner = if k >= 2 { prev[k - 2] } else { P::ZERO };
            let a = row[k - 1] - prev[k - 1];
            let b = row[k - 1] - inner;
            let den = t[i - k] * (b - a) - t[i] * b;
            let next = if P::to_dd(a).hi == 0.0 {
                row[k - 1]
            } else if P::to_dd(den).hi == 0.0 {
                nan::<P>()
            } else {
                // the quotient first, so that the scale of the values cancels before a product can underflow
                row[k - 1] + a * (t[i] * (b * recip::<P>(den)))
            };
            row.push(next);
        }
        out.push(row[i]);
        prev = row;
    }
    out
}

/// The epsilon algorithm's estimates of the limit of s_0, s_1, ...: estimate n is eps_(2 j)^(n - 2 j) with
/// j = n / 2, the transform of the highest even order that s_0..=s_n give, on the latest terms. Exact from n = 2 j on
/// for s_n = L + sum of j geometric terms c q^n. Two equal entries of a column make the entries built on them NaN.
pub fn wynn<P: Precision<Native>>(s: &[P::Scalar]) -> Vec<P::Scalar> {
    let n = s.len();
    // cols[k + 1][m] is eps_k^(m); eps_-1 is 0
    let mut cols: Vec<Vec<P::Scalar>> = vec![vec![P::ZERO; n], s.to_vec()];
    for k in 1..n {
        let (a, b) = (&cols[k - 1], &cols[k]);
        let next = (0..n - k)
            .map(|m| {
                let d = b[m + 1] - b[m];
                if P::to_dd(d).hi == 0.0 {
                    nan::<P>()
                } else {
                    a[m + 1] + recip::<P>(d)
                }
            })
            .collect();
        cols.push(next);
    }
    (0..n)
        .map(|i| {
            let j = i / 2;
            cols[2 * j + 1][i - 2 * j]
        })
        .collect()
}

/// The remainder estimate omega_n of Levin's transform, from the terms a_n = s_n - s_(n-1) of the partial sums
#[derive(Clone, Copy, Debug)]
pub enum Remainder {
    /// omega_n = a_n, for alternating series
    T,
    /// omega_n = (beta + n) a_n, for logarithmic convergence (beta > 0, usually 1)
    U(f64),
    /// omega_n = a_n a_(n+1) / (a_n - a_(n+1)), for either
    V,
}

/// Levin's estimates L_k^(from) of the limit of the partial sums s_0, s_1, ..., k = 0, 1, ...:
///
/// L_k^(n) = sum_j (-1)^j C(k, j) c_j s_(n+j) / omega_(n+j) / sum_j (-1)^j C(k, j) c_j / omega_(n+j),
/// c_j = ((beta + n + j) / (beta + n + k))^(k - 1), j = 0..=k,
///
/// with n = `from`, a_0 = s_0, and beta = 1 for the T and V estimates. Estimate k reads s_from..=s_(from+k), and with
/// [`Remainder::V`] also s_(from+k+1). A zero term or remainder estimate makes the estimates from it on NaN.
pub fn levin<P: Precision<Native>>(s: &[P::Scalar], from: usize, kind: Remainder) -> Vec<P::Scalar> {
    let term = |j: usize| if j == 0 { s[0] } else { s[j] - s[j - 1] };
    let reach = if matches!(kind, Remainder::V) { 1 } else { 0 };
    let last = s.len().saturating_sub(from + reach);
    let beta = match kind {
        Remainder::U(b) => b,
        _ => 1.0,
    };
    // 1 / omega_(from + j) for j = 0..last
    let inv_omega: Vec<P::Scalar> = (from..from + last)
        .map(|j| {
            let a = term(j);
            let w = match kind {
                Remainder::T => a,
                Remainder::U(b) => P::from_dd(DD::from_f64(b) + DD::from_f64(j as f64)) * a,
                Remainder::V => {
                    let a1 = term(j + 1);
                    a * (a1 * recip::<P>(a - a1))
                }
            };
            if P::to_dd(w).hi == 0.0 || !P::to_dd(w).hi.is_finite() {
                nan::<P>()
            } else {
                recip::<P>(w)
            }
        })
        .collect();
    (0..last)
        .map(|k| {
            let base = P::from_dd(DD::from_f64(beta) + DD::from_f64((from + k) as f64));
            let inv_base = recip::<P>(base);
            let (mut num, mut den) = (P::ZERO, P::ZERO);
            let mut binom = P::ONE;
            for j in 0..=k {
                let r = P::from_dd(DD::from_f64(beta) + DD::from_f64((from + j) as f64)) * inv_base;
                // c_j = r^(k - 1); for k = 0 the one term's weight cancels in the ratio
                let c = if k == 0 { P::ONE } else { powi::<P>(r, k - 1) };
                let w = binom * c * inv_omega[j];
                let w = if j % 2 == 1 { -w } else { w };
                num = num + w * s[from + j];
                den = den + w;
                binom = binom * of::<P>((k - j) as f64) * recip::<P>(of::<P>((j + 1) as f64));
            }
            num * recip::<P>(den)
        })
        .collect()
}

/// The estimate [`settle`] picks: its place in the estimates, its value, and its change, |value - e_(i-1)| +
/// |value - e_(i-2)|
#[derive(Clone, Copy, Debug)]
pub struct Settled<P: Precision<Native>> {
    pub index: usize,
    pub value: P::Scalar,
    pub change: f64,
}

/// The estimate e_i, i >= 2, whose change |e_i - e_(i-1)| + |e_i - e_(i-2)| is smallest, the first of equal changes,
/// as QUADPACK's epsilon routine judges its estimates (Piessens et al., QUADPACK, Springer 1983, qelg): two estimates
/// that agree by chance at a low order do not settle it unless the one before agrees too. Estimates that are not
/// finite are passed over. None when no three in a row are finite.
pub fn settle<P: Precision<Native>>(est: &[P::Scalar]) -> Option<Settled<P>> {
    (2..est.len())
        .filter_map(|i| {
            let c = mag::<P>(est[i] - est[i - 1]) + mag::<P>(est[i] - est[i - 2]);
            c.is_finite().then_some((i, c))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(index, change)| Settled {
            index,
            value: est[index],
            change,
        })
}

/// The exponent p of the leading correction of f(h) = L + a h^p + o(h^p), from each three consecutive points: the p
/// in [1/64, 64] at which (h_(i+1)^p - h_i^p) / (h_i^p - h_(i-1)^p) equals (f_(i+1) - f_i) / (f_i - f_(i-1)), by
/// bisection (the left side falls strictly in p). Entry i - 1 is the triple about point i; NaN where the ratio is not
/// reached in the interval, to a relative 1e-12 of its ends, or where the left side is not finite at an end (steps
/// too close together for f64). The h_i must be positive and strictly decreasing.
pub fn leading_exponent<P: Precision<Native>>(h: &[f64], f: &[P::Scalar]) -> Vec<f64> {
    assert_eq!(h.len(), f.len(), "leading_exponent: one value per point");
    (1..h.len().saturating_sub(1))
        .map(|i| {
            let d1 = P::to_dd(f[i] - f[i - 1]).hi;
            let d2 = P::to_dd(f[i + 1] - f[i]).hi;
            let r = d2 / d1;
            let (lx, ly) = (ln_ratio(h[i - 1], h[i]), ln_ratio(h[i], h[i + 1]));
            // (h_(i+1)^p - h_i^p) / (h_i^p - h_(i-1)^p) = x^p (1 - y^p) / (1 - x^p), x = h_i / h_(i-1), y = h_(i+1) / h_i
            let rho = |p: f64| exp(-p * lx) * (1.0 - exp(-p * ly)) / (1.0 - exp(-p * lx));
            let (mut lo, mut hi) = (ln(1.0 / 64.0), ln(64.0));
            // an exact endpoint passes, with room for the rounding of rho there
            let (r_lo, r_hi) = (rho(exp(lo)), rho(exp(hi)));
            let beyond = r > r_lo * (1.0 + 1e-12) || r < r_hi * (1.0 - 1e-12);
            let ends = r_lo.is_finite() && r_hi.is_finite();
            if !(r.is_finite() && r > 0.0) || !(lx > 0.0 && ly > 0.0) || !ends || beyond {
                return f64::NAN;
            }
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if rho(exp(mid)) > r {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            exp(0.5 * (lo + hi))
        })
        .collect()
}

/// A least-squares polynomial in t: its coefficients from degree 0 up (the limit at t = 0 first), and the root mean
/// square of its residuals
#[derive(Clone, Debug)]
pub struct PolyFit<P: Precision<Native>> {
    pub coef: Vec<P::Scalar>,
    pub rms: f64,
}

/// The polynomial of the given degree in t closest to the f_i in least squares, by modified Gram-Schmidt on the
/// columns 1, u, .., u^degree and f together (Bjorck, BIT 7 (1967) 1), with u = t scaled by a power of two so that
/// max |u| is in [1, 2). Needs at least degree + 1 points; with exactly that many it is the polynomial through them.
/// With fewer than degree + 1 distinct t, where a column of the basis is a combination of the others, the
/// coefficients and the rms are NaN.
pub fn poly_limit<P: Precision<Native>>(t: &[P::Scalar], f: &[P::Scalar], degree: usize) -> PolyFit<P> {
    let m = t.len();
    assert_eq!(m, f.len(), "poly_limit: one value per point");
    assert!(m > degree, "poly_limit: {m} points for degree {degree}");
    let big = t.iter().map(|&x| mag::<P>(x)).fold(0.0, f64::max);
    let sc = if big > 0.0 && big.is_finite() {
        pow2(-ilog2(big))
    } else {
        1.0
    };
    let u: Vec<P::Scalar> = t.iter().map(|&x| x * of::<P>(sc)).collect();
    let nc = degree + 1;
    // columns 0..nc are u^j, column nc is f
    let mut cols: Vec<Vec<P::Scalar>> = (0..nc).map(|j| u.iter().map(|&x| powi::<P>(x, j)).collect()).collect();
    cols.push(f.to_vec());
    let dot = |a: &[P::Scalar], b: &[P::Scalar]| P::dot(a.iter().copied().zip(b.iter().copied()));
    let mut r = vec![vec![P::ZERO; nc + 1]; nc];
    for j in 0..nc {
        let norm = sqrt::<P>(dot(&cols[j], &cols[j]));
        if P::to_dd(norm).hi == 0.0 {
            return PolyFit {
                coef: vec![nan::<P>(); nc],
                rms: f64::NAN,
            };
        }
        r[j][j] = norm;
        let inv = recip::<P>(norm);
        for x in cols[j].iter_mut() {
            *x = *x * inv;
        }
        let (done, rest) = cols.split_at_mut(j + 1);
        let q = &done[j];
        for (l, col) in rest.iter_mut().enumerate() {
            let rl = dot(q, col);
            r[j][j + 1 + l] = rl;
            for (x, &qv) in col.iter_mut().zip(q) {
                *x = *x - rl * qv;
            }
        }
    }
    let res = &cols[nc];
    let rms = (P::to_dd(dot(res, res)).hi / m as f64).sqrt();
    // back substitution for the coefficients in u, then c_j = c~_j sc^j
    let mut c = vec![P::ZERO; nc];
    for j in (0..nc).rev() {
        let mut v = r[j][nc];
        for l in j + 1..nc {
            v = v - r[j][l] * c[l];
        }
        c[j] = v * recip::<P>(r[j][j]);
    }
    let coef = c
        .iter()
        .enumerate()
        // one power of two at a time: exact, and no power overflows where the coefficient does not
        .map(|(j, &cj)| (0..j).fold(cj, |c, _| c * of::<P>(sc)))
        .collect();
    PolyFit { coef, rms }
}
