//! The f64 functions the solvers take from multidouble instead of the platform's libm, whose last bit differs between
//! macOS, glibc and the Windows UCRT, so that a contour's samples, a zero's place or a scaling are the same bits on
//! every platform.
use multidouble::dd::DD;
use multidouble::real::Real;

pub(crate) use multidouble::real::hypot;

/// e^x, within 1/2 ulp + 5.465 u^2 e^x (multidouble's `Real::exp` for f64)
pub(crate) fn exp(x: f64) -> f64 {
    <f64 as Real>::exp(x)
}

/// (sin x, cos x): double-double's rounded to f64, within an ulp. NaN where x is not finite or |x| > 2^52, where an
/// f64 angle no longer resolves a turn.
pub(crate) fn sin_cos(x: f64) -> (f64, f64) {
    let (s, c) = DD::from_f64(x).sin_cos();
    (s.hi, c.hi)
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
