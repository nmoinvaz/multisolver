//! The limits of sequences (`extrap`) on planted data: polynomials and a rational function of t, a limit plus
//! geometric terms, a leading correction of known exponent, and the partial sums of ln 2 and of pi^2 / 6.
use multisolver::extrap::{leading_exponent, levin, neville, poly_limit, rational, settle, wynn, Remainder};
use multisolver::prec::nan_max;
use multisolver::{Double, Native, Precision, Quad, DD};

/// x in P from an f64
fn d<P: Precision<Native>>(x: f64) -> P::Scalar {
    P::from_dd(DD::from_f64(x))
}

/// 1 / a in P, by Newton's iteration from the f64 reciprocal
fn inv<P: Precision<Native>>(a: P::Scalar) -> P::Scalar {
    let mut x = d::<P>(1.0 / P::to_dd(a).hi);
    for _ in 0..4 {
        x = x + x * (P::ONE - a * x);
    }
    x
}

/// the values in scientific notation, for the log
fn sci(v: &[f64]) -> String {
    v.iter().map(|x| format!("{x:.2e}")).collect::<Vec<_>>().join(" ")
}

/// |a - b| rounded to f64
fn off<P: Precision<Native>>(a: P::Scalar, b: P::Scalar) -> f64 {
    P::to_dd(a - b).hi.abs()
}

/// t_i = 1 / (3 + 2 i), i = 0..n, in P
fn grid<P: Precision<Native>>(n: usize) -> Vec<P::Scalar> {
    (0..n).map(|i| inv::<P>(d::<P>((3 + 2 * i) as f64))).collect()
}

/// 1/3 + sum_(j=1..5) a_j t^j, a_j = sin(7 j), at each t
fn quintic<P: Precision<Native>>(t: &[P::Scalar]) -> Vec<P::Scalar> {
    let third = inv::<P>(d::<P>(3.0));
    t.iter()
        .map(|&x| {
            (1..=5)
                .rev()
                .fold(P::ZERO, |s, j| (s + d::<P>((7.0 * j as f64).sin())) * x)
                + third
        })
        .collect()
}

/// Neville's estimates on the planted quintic, and the controls, in P: (worst error from k = 5 on, settle's error,
/// the error at k = 7 in the variable t^2, the move of estimate 7 when f_3 moves by 1e-12)
fn richardson_case<P: Precision<Native>>() -> (f64, f64, f64, f64) {
    let third = inv::<P>(d::<P>(3.0));
    let t = grid::<P>(8);
    let f = quintic::<P>(&t);
    let est = neville::<P>(&t, &f);
    let worst = est[5..].iter().map(|&e| off::<P>(e, third)).fold(0.0, nan_max);
    let s = settle::<P>(&est).unwrap();
    let t2: Vec<P::Scalar> = t.iter().map(|&x| x * x).collect();
    let wrong = off::<P>(neville::<P>(&t2, &f)[7], third);
    let mut moved = f.clone();
    moved[3] = moved[3] + d::<P>(1e-12);
    let shift = off::<P>(neville::<P>(&t, &moved)[7], est[7]);
    (worst, off::<P>(s.value, third), wrong, shift)
}

/// Pass, written before the first run: f(t) = 1/3 + sum_(j=1..5) a_j t^j at t_i = 1 / (3 + 2 i), i = 0..8: Neville's
/// estimates from k = 5 on are 1/3 within 1e-26 in double-double and 1e-56 in quad-double, and so is settle's.
/// Controls: the same values extrapolated in t^2, the wrong exponent, miss 1/3 by more than 1e-6 at k = 7, and f_3
/// moved by 1e-12 moves estimate 7 by more than 1e-20.
#[test]
fn richardson_reproduces_a_planted_polynomial() {
    for (name, (worst, settled, wrong, shift), tol) in [
        ("double-double", richardson_case::<Double>(), 1e-26),
        ("quad-double", richardson_case::<Quad>(), 1e-56),
    ] {
        println!("{name}: worst {worst:.2e}, settled {settled:.2e}; in t^2 {wrong:.2e}; f_3 moved: {shift:.2e}");
        assert!(worst <= tol && settled <= tol, "{name}: {worst:e} {settled:e}");
        assert!(
            wrong > 1e-6,
            "{name}: control, the wrong exponent went unseen ({wrong:e})"
        );
        assert!(shift > 1e-20, "{name}: control, a moved value went unseen ({shift:e})");
    }
}

/// Pass, written before the first run: f(t) = 1/3 + t / (1 + 4 t), a pole at t = -1/4, at the t_i above, i = 0..8:
/// the Bulirsch-Stoer estimates k = 2 and 3 are 1/3 within 1e-26 in double-double. Control: f_3 moved by 1e-12 moves
/// estimate 3 by more than 1e-20.
#[test]
fn rational_reproduces_a_planted_pole() {
    let third = inv::<Double>(d::<Double>(3.0));
    let t = grid::<Double>(8);
    let f: Vec<DD> = t
        .iter()
        .map(|&x| third + x * inv::<Double>(DD::ONE + x.mul_f(4.0)))
        .collect();
    let est = rational::<Double>(&t, &f);
    let errs: Vec<f64> = est.iter().map(|&e| off::<Double>(e, third)).collect();
    let poly = off::<Double>(neville::<Double>(&t, &f)[7], third);
    println!("rational: errors {}; Neville's at k = 7 {poly:.2e}", sci(&errs));
    assert!(errs[2] <= 1e-26 && errs[3] <= 1e-26, "{:e} {:e}", errs[2], errs[3]);
    let mut moved = f.clone();
    moved[3] = moved[3] + DD::from_f64(1e-12);
    let shift = off::<Double>(rational::<Double>(&t, &moved)[3], est[3]);
    println!("control: f_3 moved by 1e-12 moves estimate 3 by {shift:.2e}");
    assert!(shift > 1e-20, "control: a moved value went unseen ({shift:e})");
}

/// ln 2 in double-double
const LN2: DD = DD {
    hi: std::f64::consts::LN_2,
    lo: 2.3190468138462996e-17,
};

/// the partial sums s_n = sum_(k=1..n+1) (-1)^(k+1) / k of ln 2, n = 0..count
fn ln2_sums(count: usize) -> Vec<DD> {
    let mut s = DD::ZERO;
    (1..=count)
        .map(|k| {
            let a = inv::<Double>(DD::from_f64(k as f64));
            s = if k % 2 == 1 { s + a } else { s - a };
            s
        })
        .collect()
}

/// the partial sums s_n = sum_(k=1..n+1) 1 / k^2 of pi^2 / 6, n = 0..count, and pi^2 / 6
fn zeta2_sums(count: usize) -> (Vec<DD>, DD) {
    let mut s = DD::ZERO;
    let sums = (1..=count)
        .map(|k| {
            s = s + inv::<Double>(DD::from_f64((k * k) as f64));
            s
        })
        .collect();
    let pi = DD::TWO_PI.mul_f(0.5);
    (sums, pi * pi * inv::<Double>(DD::from_f64(6.0)))
}

/// Pass, written before the first run: s_n = 1/3 + 0.3 (-0.7)^n + 0.2 0.4^n, n = 0..12, two geometric terms: the
/// epsilon estimates n = 4 and 5 are 1/3 within 1e-26 in double-double; on 30 partial sums of ln 2 settle's estimate
/// is ln 2 within 1e-20. Control: s_10 of ln 2's sums moved by 1e-12 puts settle's estimate more than 1e-20 off.
#[test]
fn wynn_sums_geometric_terms_and_ln2() {
    let third = inv::<Double>(DD::from_f64(3.0));
    // the powers in double-double, so that the terms are geometric to its rounding
    let (mut q1, mut q2) = (DD::from_f64(0.3), DD::from_f64(0.2));
    let s: Vec<DD> = (0..12)
        .map(|_| {
            let v = third + q1 + q2;
            (q1, q2) = (q1.mul_f(-0.7), q2.mul_f(0.4));
            v
        })
        .collect();
    let est = wynn::<Double>(&s);
    let errs: Vec<f64> = est.iter().map(|&e| off::<Double>(e, third)).collect();
    println!("geometric: errors {}", sci(&errs));
    assert!(errs[4] <= 1e-26 && errs[5] <= 1e-26, "{:e} {:e}", errs[4], errs[5]);
    let sums = ln2_sums(30);
    let got = settle::<Double>(&wynn::<Double>(&sums)).unwrap();
    let err = off::<Double>(got.value, LN2);
    println!(
        "ln 2: settled at {} with change {:.2e}, error {err:.2e}",
        got.index, got.change
    );
    assert!(err <= 1e-20, "{err:e}");
    let mut moved = sums.clone();
    moved[10] = moved[10] + DD::from_f64(1e-12);
    let bad = settle::<Double>(&wynn::<Double>(&moved)).unwrap();
    let bad_err = off::<Double>(bad.value, LN2);
    println!("control: s_10 moved by 1e-12, error {bad_err:.2e}");
    assert!(bad_err > 1e-20, "control: a moved sum went unseen ({bad_err:e})");
}

/// Pass, written before the first run: on 30 partial sums of pi^2 / 6 in double-double, Levin's u estimate, with
/// beta = 1, settles within 1e-18 of pi^2 / 6 and the v estimate within 1e-14, where the epsilon algorithm's settled
/// estimate stays more than 1e-8 off; on 30 partial sums of ln 2 the t estimate settles within 1e-20. Control: s_10
/// moved by 1e-12 puts the u estimate more than 1e-18 off.
#[test]
fn levin_sums_logarithmic_and_alternating_series() {
    let (sums, zeta2) = zeta2_sums(30);
    let u = settle::<Double>(&levin::<Double>(&sums, 0, Remainder::U(1.0))).unwrap();
    let v = settle::<Double>(&levin::<Double>(&sums, 0, Remainder::V)).unwrap();
    let e = settle::<Double>(&wynn::<Double>(&sums)).unwrap();
    let (eu, ev, ee) = (
        off::<Double>(u.value, zeta2),
        off::<Double>(v.value, zeta2),
        off::<Double>(e.value, zeta2),
    );
    println!(
        "pi^2 / 6: u {eu:.2e} at {}, v {ev:.2e} at {}, epsilon {ee:.2e} at {}",
        u.index, v.index, e.index
    );
    assert!(eu <= 1e-18 && ev <= 1e-14, "{eu:e} {ev:e}");
    assert!(ee > 1e-8, "epsilon came within {ee:e}");
    let t = settle::<Double>(&levin::<Double>(&ln2_sums(30), 0, Remainder::T)).unwrap();
    let et = off::<Double>(t.value, LN2);
    println!("ln 2: t {et:.2e} at {}", t.index);
    assert!(et <= 1e-20, "{et:e}");
    let mut moved = sums.clone();
    moved[10] = moved[10] + DD::from_f64(1e-12);
    let bad = settle::<Double>(&levin::<Double>(&moved, 0, Remainder::U(1.0))).unwrap();
    let bad_err = off::<Double>(bad.value, zeta2);
    println!("control: s_10 moved by 1e-12, u error {bad_err:.2e}");
    assert!(bad_err > 1e-18, "control: a moved sum went unseen ({bad_err:e})");
}

/// Pass, written before the first run: f(h) = 1/3 + 0.7 h^1.5 - 0.4 h^3 at h_i = 1 / (10 + 3 i), i = 0..20: every
/// triple's exponent is within 0.05 of 1.5 and the last within 0.01; f = 1/3 + 0.7 h^2 gives 2 within 1e-8 at every
/// triple. Control: f_10 moved by 1e-6 puts a triple's exponent more than 0.01 from the clean one's.
#[test]
fn leading_exponent_of_planted_corrections() {
    let third = inv::<Double>(DD::from_f64(3.0));
    let h: Vec<f64> = (0..20).map(|i| 1.0 / (10 + 3 * i) as f64).collect();
    let f: Vec<DD> = h
        .iter()
        .map(|&x| {
            let hh = DD::from_f64(x);
            third + (hh * hh.sqrt()).mul_f(0.7) - (hh * hh * hh).mul_f(0.4)
        })
        .collect();
    let p = leading_exponent::<Double>(&h, &f);
    let worst = p.iter().map(|&q| (q - 1.5).abs()).fold(0.0, nan_max);
    let last = (p[p.len() - 1] - 1.5).abs();
    println!("h^1.5 - h^3: worst {worst:.2e}, last {last:.2e}");
    assert!(worst <= 0.05 && last <= 0.01, "{worst:e} {last:e}");
    let g: Vec<DD> = h
        .iter()
        .map(|&x| third + (DD::from_f64(x) * DD::from_f64(x)).mul_f(0.7))
        .collect();
    let p2 = leading_exponent::<Double>(&h, &g);
    let worst2 = p2.iter().map(|&q| (q - 2.0).abs()).fold(0.0, nan_max);
    println!("h^2: worst {worst2:.2e}");
    assert!(worst2 <= 1e-8, "{worst2:e}");
    // an exponent at the interval's end, 1/64: 2^(-64 p) = 1/2
    let end = leading_exponent::<Double>(
        &[2f64.powi(64), 1.0, 2f64.powi(-64)],
        &[2.0, 1.0, 0.5].map(DD::from_f64),
    );
    println!("endpoint: {:.15}", end[0]);
    assert!((end[0] - 1.0 / 64.0).abs() <= 1e-9, "{}", end[0]);
    let mut moved = f.clone();
    moved[10] = moved[10] + DD::from_f64(1e-6);
    let pm = leading_exponent::<Double>(&h, &moved);
    let shift = pm.iter().zip(&p).map(|(a, b)| (a - b).abs()).fold(0.0, nan_max);
    println!("control: f_10 moved by 1e-6 moves an exponent by {shift:.2e}");
    assert!(shift > 0.01, "control: a moved value went unseen ({shift:e})");
}

/// Pass, written before the first run: f(t) = 1/3 + 0.9 t - 0.6 t^2 + 0.5 t^3 at t_i = 1 / (20 + 5 i), i = 0..12 in
/// double-double: the cubic fit's limit is 1/3 within 1e-25 with rms below 1e-28; with a noise of 1e-20 of
/// alternating sign added, within 1e-16 with rms between 2e-21 and 2e-20; through exactly 4 points the fit's limit
/// is Neville's estimate 3 within 1e-25. Control: the quadratic fit of the clean data misses 1/3 by more than 1e-8
/// with rms above 1e-12.
#[test]
fn poly_limit_through_clean_and_noisy_points() {
    let third = inv::<Double>(DD::from_f64(3.0));
    let t: Vec<DD> = (0..12)
        .map(|i| inv::<Double>(DD::from_f64((20 + 5 * i) as f64)))
        .collect();
    let cubic = |x: DD| third + x * (DD::from_f64(0.9) + x * (DD::from_f64(-0.6) + x.mul_f(0.5)));
    let f: Vec<DD> = t.iter().map(|&x| cubic(x)).collect();
    let fit = poly_limit::<Double>(&t, &f, 3);
    let e = off::<Double>(fit.coef[0], third);
    println!("clean: limit {e:.2e}, rms {:.2e}", fit.rms);
    assert!(e <= 1e-25 && fit.rms <= 1e-28, "{e:e} {:e}", fit.rms);
    let noisy: Vec<DD> = f
        .iter()
        .enumerate()
        .map(|(i, &v)| v + DD::from_f64(if i % 2 == 0 { 1e-20 } else { -1e-20 }))
        .collect();
    let nf = poly_limit::<Double>(&t, &noisy, 3);
    let en = off::<Double>(nf.coef[0], third);
    println!("noisy: limit {en:.2e}, rms {:.2e}", nf.rms);
    assert!(en <= 1e-16 && nf.rms >= 2e-21 && nf.rms <= 2e-20, "{en:e} {:e}", nf.rms);
    let four = poly_limit::<Double>(&t[..4], &f[..4], 3);
    let nev = neville::<Double>(&t[..4], &f[..4])[3];
    let e4 = off::<Double>(four.coef[0], nev);
    println!("four points: fit against Neville {e4:.2e}");
    assert!(e4 <= 1e-25, "{e4:e}");
    let flat = poly_limit::<Double>(&[DD::ZERO; 4], &[DD::ONE; 4], 1);
    assert!(
        flat.coef.iter().all(|c| c.hi.is_nan()) && flat.rms.is_nan(),
        "one distinct t, degree 1"
    );
    let low = poly_limit::<Double>(&t, &f, 2);
    let el = off::<Double>(low.coef[0], third);
    println!("control: quadratic fit, limit {el:.2e}, rms {:.2e}", low.rms);
    assert!(
        el > 1e-8 && low.rms > 1e-12,
        "control: the missing degree went unseen ({el:e}, {:e})",
        low.rms
    );
}

/// Pass, written before the first run: on the estimates 1, 0.3, 0.3, 0.9, 0.51, 0.501, 0.5001, 0.50001, where two
/// early ones agree by chance, settle picks the last, with change |e_7 - e_6| + |e_7 - e_5| = 1.08e-3 within 1e-12.
/// Control: the smallest change from the one estimate before picks index 2, the chance agreement.
#[test]
fn settle_passes_over_a_chance_agreement() {
    let est: Vec<DD> = [1.0, 0.3, 0.3, 0.9, 0.51, 0.501, 0.5001, 0.50001]
        .iter()
        .map(|&x| DD::from_f64(x))
        .collect();
    let s = settle::<Double>(&est).unwrap();
    println!("settled at {} with change {:.6e}", s.index, s.change);
    assert!(
        s.index == 7 && (s.change - 1.08e-3).abs() <= 1e-12,
        "{} {:e}",
        s.index,
        s.change
    );
    let one = (1..est.len()).min_by(|&a, &b| {
        let c = |i: usize| (est[i] - est[i - 1]).hi.abs();
        c(a).total_cmp(&c(b))
    });
    assert_eq!(
        one,
        Some(2),
        "control: the one-neighbor rule did not pick the chance agreement"
    );
}

/// Pass, written before the first run: at extreme scales the transforms keep their results. With A = 2^-600, the
/// rational estimate k = 2 of A / (1 + t) at t = 7, 3, 1 is A within 1e-26 A; Levin's v estimates of the partial
/// sums of A sum 2^-k, eight of them, are finite and 2 A within 1e-28 A from k = 1 on; the exponent of 2^800,
/// 2^-400, 2^-800 against their square roots is 1/2 within 1e-9; steps 1 + 2^-51, 1 + 2^-52, 1, too close for f64,
/// give NaN; and the quadratic fit of four ones at t = 2^-600 (1, 1/2, 1/4, 1/8) is exactly 1, 0, 0.
#[test]
fn extreme_scales() {
    let a = DD::from_f64(2f64.powi(-600));
    let t = [7.0, 3.0, 1.0].map(DD::from_f64);
    let f: Vec<DD> = [8.0, 4.0, 2.0]
        .iter()
        .map(|&d| a * inv::<Double>(DD::from_f64(d)))
        .collect();
    let r = rational::<Double>(&t, &f)[2];
    let er = off::<Double>(r, a) / a.hi;
    println!("rational at 2^-600: {er:.2e} of A");
    assert!(er <= 1e-26, "{er:e}");
    let mut s = DD::ZERO;
    let sums: Vec<DD> = (0..8)
        .map(|k| {
            s = s + a.mul_f(2f64.powi(-k));
            s
        })
        .collect();
    let v = levin::<Double>(&sums, 0, Remainder::V);
    let ev = v[1..]
        .iter()
        .map(|&e| off::<Double>(e, a.mul_f(2.0)) / a.hi)
        .fold(0.0, nan_max);
    println!("Levin v at 2^-600: {} estimates, worst {ev:.2e} of A", v.len());
    assert!(ev <= 1e-28, "{ev:e}");
    let h = [2f64.powi(800), 2f64.powi(-400), 2f64.powi(-800)];
    let p = leading_exponent::<Double>(&h, &[400, -200, -400].map(|e| DD::from_f64(2f64.powi(e))))[0];
    println!("exponent across 2^800 to 2^-800: {p}");
    assert!((p - 0.5).abs() <= 1e-9, "{p}");
    let close = [1.0 + 2f64.powi(-51), 1.0 + 2f64.powi(-52), 1.0];
    let q = leading_exponent::<Double>(&close, &[1.0, 2.0, 3.0].map(DD::from_f64))[0];
    assert!(q.is_nan(), "steps too close gave {q}");
    let tt: Vec<DD> = [1.0, 0.5, 0.25, 0.125]
        .iter()
        .map(|&x| DD::from_f64(x * 2f64.powi(-600)))
        .collect();
    let fit = poly_limit::<Double>(&tt, &[DD::ONE; 4], 2);
    println!("fit at 2^-600: {:?}", fit.coef.iter().map(|c| c.hi).collect::<Vec<_>>());
    assert!(fit.coef == vec![DD::ONE, DD::ZERO, DD::ZERO], "{:?}", fit.coef);
}
