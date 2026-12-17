//! The Levenberg-Marquardt method: its Gram matrix against scalar dot products, a start where the Jacobian is singular
//! and Newton's method cannot step, its handover to Newton, and its steps in double-double reaching quad- and
//! octo-double's accuracy alone. The crate multishoot tests it on a planted multiple-shooting problem.

use multisolver::lm::{gram, levenberg_marquardt, levenberg_marquardt_with, LmOpts};
use multisolver::multidouble::linalg::ld_for;
use multisolver::newton::{lowered, newton, Lower, NewtonOpts};
use multisolver::prec::{max_abs, nan_max, parts};
use multisolver::{Double, Native, Octo, Precision, Problem, Quad, DD};

/// a J of n x n with entries sin(3 i + 7 j) + i j / n^2 in double-double (nonzero lo parts), as `Problem::jacobian`
/// lays it out, rows n..ld filled with 1e300 (which `gram` must ignore), and b_i = cos(i)
fn matrix(n: usize, bump: f64) -> (Vec<Vec<f64>>, usize, Vec<DD>) {
    let ld = ld_for(n);
    let mut c = vec![vec![1e300; ld * n]; 2];
    for j in 0..n {
        for i in 0..n {
            let mut v = DD::new(((3 * i + 7 * j) as f64).sin(), 1e-17 * ((i + j) as f64).cos())
                + DD::from_f64((i * j) as f64 / (n * n) as f64);
            if (i, j) == (2, 3) {
                v = v * DD::new(1.0, bump);
            }
            (c[0][j * ld + i], c[1][j * ld + i]) = (v.hi, v.lo);
        }
    }
    (c, ld, (0..n).map(|i| DD::from_f64((i as f64).cos())).collect())
}

/// a wrong input given to `gram`
#[derive(Clone, Copy, Debug)]
enum Fault {
    None,
    /// entry (2, 3) of J off by 1e-20 relative
    J,
    /// b_3 off by 1e-20 relative
    B,
    /// b_0 NaN
    Nan,
}

/// the largest difference of `gram`, given the fault, from scalar dot products of the true columns and b (padding
/// excluded), relative to max |G|: (G's, g's), NaN where any difference is
fn gram_vs_scalar(fault: Fault, par: bool) -> (f64, f64) {
    let n = 21;
    let (c, ld, b) = matrix(n, 0.0);
    let (cb, _, _) = matrix(n, if matches!(fault, Fault::J) { 1e-20 } else { 0.0 });
    let mut bb = b.clone();
    match fault {
        Fault::B => bb[3] = bb[3] * DD::new(1.0, 1e-20),
        Fault::Nan => bb[0] = DD::from_f64(f64::NAN),
        _ => {}
    }
    let (g, jb) = gram::<Double>(n, ld, &cb, &bb, par);
    let col = |j: usize| -> Vec<DD> { (0..n).map(|i| DD::new(c[0][j * ld + i], c[1][j * ld + i])).collect() };
    let dot = |x: &[DD], y: &[DD]| <Double as Precision<Native>>::dot(x.iter().copied().zip(y.iter().copied()));
    let (mut eg, mut ej, mut scale) = (0.0f64, 0.0f64, 0.0f64);
    for j in 0..n {
        for i in 0..n {
            let want = dot(&col(i), &col(j));
            let got = DD::new(g[0][j * ld + i], g[1][j * ld + i]);
            eg = nan_max(eg, (got - want).hi.abs());
            scale = nan_max(scale, want.hi.abs());
        }
        ej = nan_max(ej, (jb[j] - dot(&col(j), &b)).hi.abs());
    }
    (eg / scale, ej / scale)
}

/// the checks of `gram`: [G, g] within 1e-30 relative of the scalar dot products
fn gram_checks((eg, ej): (f64, f64)) -> [bool; 2] {
    [eg <= 1e-30, ej <= 1e-30]
}

/// Pass, written before the first run: G = J^T J and g = J^T b from `gram` agree with scalar double-double dot
/// products of the columns to 1e-30 relative, with the padding rows full of 1e300 ignored. The controls: one entry of
/// J off by 1e-20 relative fails both checks, b_3 off by 1e-20 relative fails g's, and a NaN in b fails g's.
#[test]
fn gram_matches_scalar_dot_products() {
    for par in [false, true] {
        for (fault, want) in [
            (Fault::None, [true; 2]),
            (Fault::J, [false; 2]),
            (Fault::B, [true, false]),
            (Fault::Nan, [true, false]),
        ] {
            let (eg, ej) = gram_vs_scalar(fault, par);
            println!("gram against scalar dots, par={par}, {fault:?}: G {eg:.3e}, g {ej:.3e}");
            assert_eq!(gram_checks((eg, ej)), want, "par={par}, {fault:?}");
        }
    }
}

/// F(z) = (z0^2 + z1^2 - 1, z0 - z1): the circle and the diagonal, roots +-(1, 1) / sqrt(2). Its Jacobian
/// [[2 z0, 2 z1], [1, -1]] is singular on z1 = -z0.
struct Circle;

fn sc<P: Precision<Native>>(z: &[&[f64]], i: usize) -> P::Scalar {
    P::from_raw(&z.iter().map(|p| p[i]).collect::<Vec<_>>())
}

impl<P: Precision<Native>> Problem<P> for Circle {
    fn len(&self) -> usize {
        2
    }
    fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<P::Scalar>, String> {
        let (a, b) = (sc::<P>(z, 0), sc::<P>(z, 1));
        Ok(vec![a * a + b * b - P::ONE, a - b])
    }
    fn jacobian(&self, z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        let (a, b) = (sc::<P>(z, 0), sc::<P>(z, 1));
        let two = P::from_dd(DD::from_f64(2.0));
        let ld = ld_for(2);
        let mut c = vec![vec![0.0; ld * 2]; P::PARTS];
        for (q, cq) in c.iter_mut().enumerate() {
            cq[0] = P::part(two * a, q);
            cq[1] = P::part(P::ONE, q);
            cq[ld] = P::part(two * b, q);
            cq[ld + 1] = P::part(-P::ONE, q);
        }
        Ok((c, ld))
    }
}

/// (0.5, -0.5) in P's parts: on the line where the Jacobian is singular, with J^T F = (0.5, -0.5) nonzero
fn singular_start<P: Precision<Native>>() -> Vec<Vec<f64>> {
    (0..P::PARTS)
        .map(|q| if q == 0 { vec![0.5, -0.5] } else { vec![0.0, 0.0] })
        .collect()
}

/// LM in P from the singular start, handing over to Newton below 1e-12: (converged, LM steps, final z)
fn circle<P: Precision<Native>>(tol: f64) -> (bool, usize, Vec<Vec<f64>>) {
    let mut z = singular_start::<P>();
    let opts = LmOpts {
        tol,
        ..Default::default()
    };
    let rep = levenberg_marquardt::<P, _>(&Circle, &mut z, &opts).unwrap();
    (rep.converged, rep.mu.len(), z)
}

/// (max |F|, |z0 - z1|, |2 z0^2 - 1|) of Circle at z in P
fn circle_errors<P: Precision<Native>>(z: &[Vec<f64>]) -> (f64, f64, f64) {
    let (a, b) = (sc::<P>(&parts(z), 0), sc::<P>(&parts(z), 1));
    let f = max_abs::<P>(&Problem::<P>::residual(&Circle, &parts(z), false).unwrap());
    let two = P::from_dd(DD::from_f64(2.0));
    (f, P::to_dd(a - b).hi.abs(), P::to_dd(two * a * a - P::ONE).hi.abs())
}

/// the accuracy checks of a root of Circle: [max |F|, |z0 - z1|, |2 z0^2 - 1|] each at most tol
fn circle_checks((f, d, r): (f64, f64, f64), tol: f64) -> [bool; 3] {
    [f <= tol, d <= tol, r <= tol]
}

/// LM from the singular start in P passes the checks at tol, and its root with eps added to z0 (the control) fails
/// all three
fn circle_case<P: Precision<Native>>(name: &str, tol: f64, eps: f64) {
    let (ok, steps, z) = circle::<P>(tol);
    let (f, d, r) = circle_errors::<P>(&z);
    println!("{name}: converged {ok} after {steps} LM steps, max |F| {f:.3e}, |z0 - z1| {d:.3e}, |2 z0^2 - 1| {r:.3e}");
    assert!(ok && circle_checks((f, d, r), tol) == [true; 3]);
    let mut zw = z.clone();
    let a = sc::<P>(&parts(&z), 0) + P::from_dd(DD::from_f64(eps));
    for (q, p) in zw.iter_mut().enumerate() {
        p[0] = P::part(a, q);
    }
    let (f, d, r) = circle_errors::<P>(&zw);
    println!("control, z0 off by {eps:.0e}: max |F| {f:.3e}, |z0 - z1| {d:.3e}, |2 z0^2 - 1| {r:.3e}");
    assert_eq!(circle_checks((f, d, r), tol), [false; 3], "control did not fire");
}

/// Pass, written before the first run: from (0.5, -0.5), where the Jacobian is singular, LM reaches the root to
/// max |F| <= 1e-28 in double-double and 1e-60 in quad-double (with its handover to Newton), within 50 LM steps, with
/// z0 = z1 and 2 z0^2 = 1 to the same accuracy. The controls: the root with z0 off by 1e-20 (1e-50 in quad-double)
/// fails all three checks, and Newton's method from the same start fails there, its LU singular or its steps not
/// converging.
#[test]
fn lm_starts_where_the_jacobian_is_singular() {
    circle_case::<Double>("double-double", 1e-28, 1e-20);
    circle_case::<Quad>("quad-double", 1e-60, 1e-50);
    let mut z = singular_start::<Double>();
    let nr = newton::<Double, _>(&Circle, &mut z, &NewtonOpts::default());
    println!(
        "control, Newton from the same start: {:?}",
        nr.as_ref().map(|r| r.converged)
    );
    assert!(nr.map_or(true, |r| !r.converged), "control did not fire");
}

/// F(z) = (1e-14 (z0 - 1), 0): the root z0 = 1 for every z1, with the Jacobian [[1e-14, 0], [0, 0]] singular
/// everywhere
struct Weak;

impl Problem<Double> for Weak {
    fn len(&self) -> usize {
        2
    }
    fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<DD>, String> {
        Ok(vec![
            DD::from_f64(1e-14) * (DD::new(z[0][0], z[1][0]) - DD::ONE),
            DD::ZERO,
        ])
    }
    fn jacobian(&self, _z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        let ld = ld_for(2);
        let mut c = vec![vec![0.0; ld * 2]; 2];
        c[0][0] = 1e-14;
        Ok((c, ld))
    }
}

/// Pass, written before the first run: from (0, 0), where max |F| = 1e-14 is below the handover's 1e-12 and the
/// Jacobian is singular, LM returns, converged, with max |F| <= 1e-28 and no Newton report (Newton returned an
/// error). The control: Newton from the same start returns that error, which the handover used to pass on, and the
/// check rejects it.
#[test]
fn lm_goes_on_where_the_handover_fails() {
    let check = |r: &Result<(bool, f64), String>| matches!(r, Ok((true, f)) if *f <= 1e-28);
    let mut z = vec![vec![0.0; 2]; 2];
    let lm = levenberg_marquardt::<Double, _>(&Weak, &mut z, &LmOpts::default());
    let newton_report = lm.as_ref().map(|r| r.newton.is_some()).map_err(|e| e.clone());
    let lm = lm.map(|r| {
        (
            r.converged,
            max_abs::<Double>(&Weak.residual(&parts(&z), false).unwrap()),
        )
    });
    println!("LM from (0, 0): {lm:?}, Newton report {newton_report:?}");
    assert!(check(&lm) && newton_report == Ok(false));
    let mut z = vec![vec![0.0; 2]; 2];
    let nr =
        newton::<Double, _>(&Weak, &mut z, &NewtonOpts::default()).map(|r| (r.converged, *r.fnorm.last().unwrap()));
    println!("control, Newton from (0, 0): {nr:?}");
    assert!(!check(&nr), "control did not fire");
}

/// F(z) = z, whose Newton step lands on the root 0 exactly
struct Ident;

impl Problem<Quad> for Ident {
    fn len(&self) -> usize {
        1
    }
    fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<<Quad as Precision<Native>>::Scalar>, String> {
        Ok(vec![sc::<Quad>(z, 0)])
    }
    fn jacobian(&self, _z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        let ld = ld_for(1);
        let mut c = vec![vec![0.0; ld]; 4];
        c[0][0] = 1.0;
        Ok((c, ld))
    }
}

/// Pass, written before the first run: from z = 1e-30 in quad-double with tol 1e-60, LM hands over to Newton at once
/// and reports convergence with max |F| <= 1e-60 at its final state, the last max |F| of its report. The controls:
/// Newton with its own default tolerance (1e-28), as the handover used to run it, reports convergence at max |F| =
/// 1e-30, and LM's report without Newton's final entry ends at 1e-30; the check rejects both.
#[test]
fn lm_hands_over_with_its_own_tolerance() {
    // (converged, the report's last max |F|, max |F| at the final state)
    let check = |converged: bool, reported: f64, f: f64| converged && f <= 1e-60 && reported == f;
    let start = || vec![vec![1e-30], vec![0.0], vec![0.0], vec![0.0]];
    let fmax = |z: &[Vec<f64>]| max_abs::<Quad>(&Ident.residual(&parts(z), false).unwrap());
    let mut z = start();
    let opts = LmOpts {
        tol: 1e-60,
        ..Default::default()
    };
    let rep = levenberg_marquardt::<Quad, _>(&Ident, &mut z, &opts).unwrap();
    let last = *rep.fnorm.last().unwrap();
    println!(
        "LM to 1e-60: converged {}, max |F| {:.3e}, reported {last:.3e}, handed over {}",
        rep.converged,
        fmax(&z),
        rep.newton.is_some()
    );
    assert!(check(rep.converged, last, fmax(&z)) && rep.newton.is_some());
    let before = rep.fnorm[rep.fnorm.len() - 2];
    println!("control, report without Newton's final entry: reported {before:.3e}");
    assert!(!check(rep.converged, before, fmax(&z)), "control did not fire");
    let mut z = start();
    let nr = newton::<Quad, _>(&Ident, &mut z, &NewtonOpts::default()).unwrap();
    println!(
        "control, Newton at its own tolerance: converged {}, max |F| {:.3e}",
        nr.converged,
        fmax(&z)
    );
    assert!(
        !check(nr.converged, *nr.fnorm.last().unwrap(), fmax(&z)),
        "control did not fire"
    );
}

/// F(z) = z - 1, its residual an error past `limit` (an integration that fails away from the start)
struct Fragile {
    limit: f64,
}

impl Problem<Double> for Fragile {
    fn len(&self) -> usize {
        1
    }
    fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<DD>, String> {
        let a = DD::new(z[0][0], z[1][0]);
        if a.hi > self.limit {
            return Err("integration failed".into());
        }
        Ok(vec![a - DD::ONE])
    }
    fn jacobian(&self, _z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        let ld = ld_for(1);
        let mut c = vec![vec![0.0; ld]; 2];
        c[0][0] = 1.0;
        Ok((c, ld))
    }
}

/// Pass, written before the first run: with the residual an error past z = 0.5, LM from 0 returns that error at its
/// first trial state, near 1. The control: with the residual valid up to 2, LM converges, and the check, which wants
/// the error, rejects that result.
#[test]
fn lm_returns_the_problems_error() {
    let check = |r: &Result<bool, String>| matches!(r, Err(e) if e == "integration failed");
    let run = |limit: f64| {
        let mut z = vec![vec![0.0], vec![0.0]];
        levenberg_marquardt::<Double, _>(&Fragile { limit }, &mut z, &LmOpts::default()).map(|r| r.converged)
    };
    let r = run(0.5);
    println!("residual an error past 0.5: {r:?}");
    assert!(check(&r));
    let r = run(2.0);
    println!("control, residual valid up to 2: {r:?}");
    assert!(!check(&r), "control did not fire");
}

/// Pass, written before the first run: with its handover's Newton matrix the Jacobian rounded to double-double
/// (`Lowered`), LM from the singular start reaches the root of Circle to 1e-60 in quad-double and 1e-120 in
/// octo-double within 50 LM steps, the handover's Newton run converged, and passes the three checks of
/// `circle_checks`. The control: its root with z0 off by 1e-50 (1e-110 in octo-double) fails all three.
#[test]
fn lm_hands_over_to_newton_with_lowered_factors() {
    fn case<P: Precision<Native>>(name: &str, tol: f64, eps: f64) {
        let mut z = singular_start::<P>();
        let opts = LmOpts {
            tol,
            ..Default::default()
        };
        let rep = levenberg_marquardt_with::<P, _, _>(&Circle, &mut z, &opts, |z| {
            lowered::<P, _>(&Circle, z, Lower::Double, false)
        })
        .unwrap();
        let handed = rep.newton.as_ref().is_some_and(|r| r.converged);
        let (f, d, r) = circle_errors::<P>(&z);
        println!(
            "{name}: converged {} after {} LM steps, Newton converged {handed}, max |F| {f:.3e}, |z0 - z1| {d:.3e}, \
             |2 z0^2 - 1| {r:.3e}",
            rep.converged,
            rep.mu.len()
        );
        assert!(
            rep.converged && handed && circle_checks((f, d, r), tol) == [true; 3],
            "{name}"
        );
        let mut zw = z.clone();
        let a = sc::<P>(&parts(&z), 0) + P::from_dd(DD::from_f64(eps));
        for (q, p) in zw.iter_mut().enumerate() {
            p[0] = P::part(a, q);
        }
        let e = circle_errors::<P>(&zw);
        assert_eq!(circle_checks(e, tol), [false; 3], "{name}: control did not fire");
    }
    case::<Quad>("quad-double", 1e-60, 1e-50);
    case::<Octo>("octo-double", 1e-120, 1e-110);
}

const NP: usize = 12;

/// F(z) = A z + 0.1 z^3 - b in P, the cube by entries, A dense and diagonally dominant with entries of parts below
/// double-double's (v + 1e-17 v + 1e-40 v), b = A z* + 0.1 z*^3 for z*_i = 0.5 + 0.1 sin(i). With `rounded` the
/// residual takes A rounded to double-double, its root then off z* by about 1e-40.
struct Planted<P: Precision<Native>> {
    a: Vec<Vec<P::Scalar>>,
    b: Vec<P::Scalar>,
    rounded: bool,
}

impl<P: Precision<Native>> Planted<P> {
    fn new(rounded: bool) -> (Self, Vec<P::Scalar>) {
        let s = |x: f64| P::from_dd(DD::from_f64(x));
        let a: Vec<Vec<P::Scalar>> = (0..NP)
            .map(|i| {
                (0..NP)
                    .map(|j| {
                        let v = if i == j {
                            4.0
                        } else {
                            0.5 * ((3 * i + 5 * j) as f64).sin()
                        };
                        P::from_dd(DD::new(v, v * 1e-17)) + s(v * 1e-40)
                    })
                    .collect()
            })
            .collect();
        let zs: Vec<P::Scalar> = (0..NP).map(|i| s(0.5 + 0.1 * (i as f64).sin())).collect();
        let mut pr = Planted {
            a,
            b: vec![P::ZERO; NP],
            rounded: false,
        };
        pr.b = pr.terms(&zs);
        pr.rounded = rounded;
        (pr, zs)
    }

    /// A z + 0.1 z^3, A rounded to double-double with `rounded`
    fn terms(&self, z: &[P::Scalar]) -> Vec<P::Scalar> {
        let c = P::from_dd(DD::from_f64(0.1));
        self.a
            .iter()
            .zip(z)
            .map(|(row, &zi)| {
                let az = P::dot(row.iter().zip(z).map(|(&a, &x)| {
                    let a = if self.rounded { P::from_dd(P::to_dd(a)) } else { a };
                    (a, x)
                }));
                az + c * zi * zi * zi
            })
            .collect()
    }
}

impl<P: Precision<Native>> Problem<P> for Planted<P> {
    fn len(&self) -> usize {
        NP
    }
    fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<P::Scalar>, String> {
        let z: Vec<P::Scalar> = (0..NP).map(|i| sc::<P>(z, i)).collect();
        Ok(self.terms(&z).iter().zip(&self.b).map(|(&t, &b)| t - b).collect())
    }
    fn jacobian(&self, z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        let ld = ld_for(NP);
        let c3 = P::from_dd(DD::from_f64(0.3));
        let mut c = vec![vec![0.0; ld * NP]; P::PARTS];
        for (i, row) in self.a.iter().enumerate() {
            let zi = sc::<P>(z, i);
            for (j, &a) in row.iter().enumerate() {
                let v = if i == j { a + c3 * zi * zi } else { a };
                for (q, cq) in c.iter_mut().enumerate() {
                    cq[j * ld + i] = P::part(v, q);
                }
            }
        }
        Ok((c, ld))
    }
}

/// LM in P on Planted from z = 1 to `tol` without the handover: (converged, LM steps, max |F| of the exact residual,
/// max |z - z*|)
fn lm_alone<P: Precision<Native>>(tol: f64, rounded: bool) -> (bool, usize, f64, f64) {
    let (pr, zs) = Planted::<P>::new(rounded);
    let mut z: Vec<Vec<f64>> = (0..P::PARTS)
        .map(|q| vec![if q == 0 { 1.0 } else { 0.0 }; NP])
        .collect();
    let opts = LmOpts {
        tol,
        newton_after: 0.0,
        par: false,
        ..Default::default()
    };
    let rep = levenberg_marquardt::<P, _>(&pr, &mut z, &opts).unwrap();
    let (exact, _) = Planted::<P>::new(false);
    let f = max_abs::<P>(&exact.residual(&parts(&z), false).unwrap());
    let err = (0..NP)
        .map(|i| P::to_dd(sc::<P>(&parts(&z), i) - zs[i]).hi.abs())
        .fold(0.0, nan_max);
    (rep.converged, rep.mu.len(), f, err)
}

/// Pass, written before the first run: with no handover (`newton_after` 0), LM's steps solved in double-double from
/// J and F rounded to it, LM from z = 1 on Planted, whose matrix has parts below double-double's, converges within
/// 50 LM steps to max |F| <= 1e-60 with max |z - z*| <= 1e-59 in quad-double, and to 1e-120 and 1e-119 in
/// octo-double: the residual in P sets the accuracy. The control: with the residual's matrix rounded to double-double,
/// the steps' precision, LM converges to a root off z* by about 1e-40 and fails both checks.
#[test]
fn lm_alone_reaches_the_precision_from_double_double_steps() {
    let checks = |(_, _, f, err): (bool, usize, f64, f64), tol: f64| [f <= tol, err <= 10.0 * tol];
    let case = |name: &str, r: (bool, usize, f64, f64), tol: f64, want: [bool; 2]| {
        println!(
            "{name}: converged {} after {} LM steps, max |F| {:.3e}, max |z - z*| {:.3e}",
            r.0, r.1, r.2, r.3
        );
        assert!(r.0 && r.1 <= 50, "{name}: LM did not converge");
        assert_eq!(checks(r, tol), want, "{name}");
    };
    case("quad-double", lm_alone::<Quad>(1e-60, false), 1e-60, [true; 2]);
    case("octo-double", lm_alone::<Octo>(1e-120, false), 1e-120, [true; 2]);
    case(
        "control, quad-double, residual rounded to double-double",
        lm_alone::<Quad>(1e-60, true),
        1e-60,
        [false; 2],
    );
}

#[test]
fn gram_ignores_padding_and_matches_serial_bits() {
    fn check<P: Precision<Native>>(n: usize) {
        let ld = ld_for(n) + 8;
        let mut c = vec![vec![f64::NAN; n * ld]; P::PARTS];
        let b: Vec<_> = (0..n).map(|i| P::from_dd(DD::from_f64((i + 1) as f64))).collect();
        for j in 0..n {
            for i in 0..n {
                let x = if i == j { b[i] } else { P::ZERO };
                for (q, part) in c.iter_mut().enumerate() {
                    part[j * ld + i] = P::part(x, q);
                }
            }
        }
        let (g, v) = gram::<P>(n, ld, &c, &b, false);
        let (gp, vp) = gram::<P>(n, ld, &c, &b, true);
        for i in 0..n {
            assert_eq!(v[i], b[i] * b[i]);
            for q in 0..P::PARTS {
                assert_eq!(P::part(v[i], q).to_bits(), P::part(vp[i], q).to_bits());
                for r in 0..ld {
                    let k = i * ld + r;
                    assert_eq!(g[q][k].to_bits(), gp[q][k].to_bits());
                    assert_eq!(g[q][k], if r == i { P::part(v[i], q) } else { 0.0 });
                }
            }
        }
        if n > 0 {
            c[0][n - 1] += 1.0;
            assert_ne!(gram::<P>(n, ld, &c, &b, true).1, v);
        }
    }
    for n in [0, 8, 9, 17] {
        check::<Double>(n);
        check::<Quad>(n);
        check::<Octo>(n);
    }
}

/// The last bit of the first mask, the first bit of the next, and the partial block all contribute.
#[test]
fn gram_sparse_groups_preserve_low_parts_and_order() {
    let n = 521;
    let ld = ld_for(n) + 8;
    let mut c = vec![vec![0.0; ld * n]; 2];
    for part in &mut c {
        for col in part.chunks_exact_mut(ld) {
            col[n..].fill(f64::NAN);
        }
    }
    for (row, x, y) in [(0, 2.0, -0.0), (511, 3.0, 7.0), (512, 4.0, 11.0), (520, 5.0, 13.0)] {
        c[0][row] = x;
        c[0][ld + row] = y;
    }
    c[1][ld] = 1e-18;
    let rhs = vec![DD::ZERO; n];
    for par in [false, true] {
        let (g, _) = gram::<Double>(n, ld, &c, &rhs, par);
        for k in [1, ld] {
            assert_eq!(g[0][k], 130.0);
            assert_eq!(g[1][k].to_bits(), 2e-18_f64.to_bits());
        }
    }
    // Dropping the low-only block must change the product.
    c[1][ld] = 0.0;
    let (g, _) = gram::<Double>(n, ld, &c, &rhs, false);
    assert_eq!(g[1][ld], 0.0);
}

#[test]
fn gram_sparse_columns_keep_zero_times_infinity() {
    let n = 64;
    let mut c = vec![vec![0.0; n * n]; 2];
    c[0][0] = f64::INFINITY;
    let (g, _) = gram::<Double>(n, n, &c, &vec![DD::ZERO; n], false);
    assert!(g[0][n].is_nan());
    assert!(g[0][1].is_nan());
    assert_eq!(g[0][n + 1], 0.0);
}
