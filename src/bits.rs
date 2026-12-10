//! Powers of two and binary exponents taken from an f64's bits, so that no scale the solvers pick depends on the
//! platform's libm or on how the compiler evaluates `f64::powi`.

/// 2^e, exact for -1074 <= e <= 1023
pub(crate) const fn pow2(e: i32) -> f64 {
    if e >= -1022 {
        f64::from_bits(((e + 1023) as u64) << 52)
    } else {
        f64::from_bits(1u64 << (e + 1074))
    }
}

/// floor(log2 a) for finite a > 0, from the exponent bits (a subnormal a scaled up by 2^64 first)
pub(crate) fn ilog2(a: f64) -> i32 {
    let (a, off) = if a < f64::MIN_POSITIVE {
        (a * pow2(64), -64)
    } else {
        (a, 0)
    };
    ((a.to_bits() >> 52) & 0x7ff) as i32 - 1023 + off
}

#[cfg(test)]
mod tests {
    use super::*;

    /// the first e from -1074 to 1023 where f(e) differs from the product of doubles or halves that reaches 2^e
    fn pow2_mismatch(f: impl Fn(i32) -> f64) -> Option<i32> {
        let mut p = 1.0f64;
        for e in 0..=1023 {
            if f(e) != p {
                return Some(e);
            }
            p *= 2.0;
        }
        let mut p = 1.0f64;
        for e in (-1074..=0).rev() {
            if f(e) != p {
                return Some(e);
            }
            p *= 0.5;
        }
        None
    }

    /// pow2 against the products of halves and doubles that reach each exponent, every e from -1074 to 1023; ilog2 of
    /// 2^e, of the f64 below and above it, and of a subnormal. Controls: a pow2 without its subnormal branch fails the
    /// products below 2^-1022; an ilog2 that rounds a significand of 2 - 2^-52 up to the next power, as floor(log2 a)
    /// by a rounded log2 can, fails the case below a power of two.
    #[test]
    fn powers_and_exponents_from_bits() {
        assert_eq!(pow2_mismatch(pow2), None);
        assert_eq!(
            pow2_mismatch(|e| f64::from_bits(((e + 1023).max(0) as u64) << 52)),
            Some(-1023),
            "control: the pow2 without subnormals was not caught"
        );
        for e in -1074..=1023 {
            let x = pow2(e);
            assert_eq!(ilog2(x), e);
            // above 2^-1074 the next f64 is 2^-1073
            if e > -1074 {
                assert_eq!(ilog2(x.next_up()), e);
                assert_eq!(ilog2(x.next_down()), e - 1);
            }
        }
        assert_eq!(ilog2(f64::MAX), 1023);
        assert_eq!(ilog2(3.0 * pow2(-1074)), -1073);
        let rounded_up = |a: f64| {
            let e = ilog2(a);
            if a / pow2(e) >= 2.0 - pow2(-52) {
                e + 1
            } else {
                e
            }
        };
        assert_ne!(
            rounded_up(pow2(10).next_down()),
            9,
            "control: the rounded-up exponent was not caught"
        );
    }
}
