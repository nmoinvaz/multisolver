//! The f64 functions the solvers take from multidouble instead of the platform's libm, whose last bit differs between
//! macOS, glibc and the Windows UCRT, so that a contour's samples, a zero's place or a scaling are the same bits on
//! every platform.
use multidouble::dd::DD;
use multidouble::real::Real;

// 2^e and floor(log2 |a|) from the bits, where f64::powi is left to the optimizer and a rounded log2 can step up
pub(crate) use multidouble::dd::{ilog2, pow2i as pow2};
pub(crate) use multidouble::real::{atan2, hypot};

/// e^x, within 1/2 ulp + 5.465 u^2 e^x (multidouble's `Real::exp` for f64)
pub(crate) fn exp(x: f64) -> f64 {
    <f64 as Real>::exp(x)
}

/// ln x, within 1/2 ulp + 15.351 u^2 |ln x| + 2^-1071 (multidouble's `Real::ln` for f64)
pub(crate) fn ln(x: f64) -> f64 {
    <f64 as Real>::ln(x)
}

/// (sin x, cos x): double-double's rounded to f64, within an ulp. NaN where x is not finite or |x| > 2^52, where an
/// f64 angle no longer resolves a turn.
pub(crate) fn sin_cos(x: f64) -> (f64, f64) {
    let (s, c) = DD::from_f64(x).sin_cos();
    (s.hi, c.hi)
}

/// x^(1/k) for x >= 0 (multidouble's `powr`), the k-th root itself rather than x^RN(1/k)
pub(crate) fn root(x: f64, k: u32) -> f64 {
    multidouble::powr::powr(x, 1, k)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prec::nan_max;

    /// the distance of a from b in f64 steps, for finite values of one sign (u64::MAX across signs or not finite)
    fn ulps(a: f64, b: f64) -> u64 {
        if a == b {
            0
        } else if !a.is_finite() || !b.is_finite() || a.is_sign_negative() != b.is_sign_negative() {
            u64::MAX
        } else {
            a.to_bits().abs_diff(b.to_bits())
        }
    }

    /// the largest distance from libm in ulps of sin_cos-like f over 4001 angles in [-20, 20]
    fn trig_ulps(f: impl Fn(f64) -> (f64, f64)) -> u64 {
        (0..=4000)
            .map(|i| -20.0 + i as f64 * 0.01 + 1e-9)
            .map(|x| {
                let (s, c) = f(x);
                ulps(s, x.sin()).max(ulps(c, x.cos()))
            })
            .max()
            .unwrap()
    }

    /// sin_cos against libm, both within an ulp of the true values. Pass: within 1 ulp of libm over [-20, 20]; NaN at
    /// infinity and at 2^53; and exp(-inf) = 0, exp(inf) = inf, which the callers' zeros rely on. Control: sin and cos
    /// swapped fail the check.
    #[test]
    fn sin_cos_tracks_libm() {
        let t = trig_ulps(sin_cos);
        println!("sin_cos within {t} ulp of libm on [-20, 20]");
        assert!(t <= 1);
        assert!(sin_cos(f64::INFINITY).0.is_nan() && sin_cos(2f64.powi(53)).1.is_nan());
        assert_eq!(exp(f64::NEG_INFINITY), 0.0);
        assert_eq!(exp(f64::INFINITY), f64::INFINITY);
        let swapped = trig_ulps(|x| {
            let (s, c) = sin_cos(x);
            (c, s)
        });
        assert!(swapped > 1, "control: sin and cos swapped went unseen");
    }

    /// the largest |r^k / x - 1| / 2^-52 of root-like f over x from 1e-300 to 1e300 and k = 2, 3, 5, 7, with r^k in
    /// double-double; NaN if any is
    fn root_error(f: impl Fn(f64, u32) -> f64) -> f64 {
        let mut worst = 0.0f64;
        for e in (-300..=300).step_by(7) {
            let x = 1.37 * 10f64.powi(e);
            for k in [2u32, 3, 5, 7] {
                let r = DD::from_f64(f(x, k));
                let rk = (0..k).fold(DD::ONE, |p, _| p * r);
                worst = nan_max(worst, ((rk / DD::from_f64(x)) - DD::ONE).hi.abs() / f64::EPSILON);
            }
        }
        worst
    }

    /// root(x, k), whose rounding to f64 moves r^k by about k / 2 ulps. Pass: r^k within 2 k ulps of x for x from
    /// 1e-300 to 1e300 and k up to 7, root(0, k) = 0 and root(inf, k) = inf, and ln(0) = -inf. Controls: x^RN(1/k)
    /// (powf), off by about |ln x| ulps of the exponent, fails the check, and so does a root NaN at one sample.
    #[test]
    fn root_is_the_kth_root() {
        let r = root_error(root);
        println!("root(x, k)^k within {r:.2} ulp of x");
        assert!(r <= 14.0);
        assert_eq!(root(0.0, 3), 0.0);
        assert_eq!(root(f64::INFINITY, 3), f64::INFINITY);
        assert_eq!(ln(0.0), f64::NEG_INFINITY);
        let powf = root_error(|x, k| x.powf(1.0 / k as f64));
        assert!(powf > 14.0, "control: powf's root, {powf:.2} ulp, went unseen");
        let one_nan = root_error(|x, k| if x < 1e-299 && k == 3 { f64::NAN } else { root(x, k) });
        assert!(one_nan.is_nan(), "control: a NaN root, {one_nan:.2} ulp, went unseen");
    }
}
