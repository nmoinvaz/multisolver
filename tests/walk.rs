//! Natural continuation on branches known in closed form: planted polynomials, whose prediction errors are exact
//! products of the steps; Bratu's two-point problem, which folds; and a periodic problem whose solution, the Poisson
//! kernel, needs more points as the parameter falls.

use multisolver::arclength::{self, ArcOpts, AtParam};
use multisolver::multidouble::linalg::ld_for;
use multisolver::newton::{exact, newton, NewtonOpts};
use multisolver::prec::{max_abs, nan_max, parts};
use multisolver::walk::{walk, End, Point, Report, Taken, Verdict, Walk, WalkOpts};
use multisolver::{Double, Family, Native, Precision, Problem, Quad, DD};

fn dd(x: f64) -> DD {
    DD::from_f64(x)
}

fn values(z: &[&[f64]]) -> Vec<DD> {
    z[0].iter().zip(z[1]).map(|(&hi, &lo)| DD { hi, lo }).collect()
}

fn state(v: &[DD]) -> Vec<Vec<f64>> {
    vec![v.iter().map(|x| x.hi).collect(), v.iter().map(|x| x.lo).collect()]
}

/// max |z - truth|
fn off(z: &[Vec<f64>], truth: &[DD]) -> f64 {
    assert_eq!(z[0].len(), truth.len());
    values(&parts(z))
        .iter()
        .zip(truth)
        .map(|(&a, &b)| (a - b).hi.abs())
        .fold(0.0, nan_max)
}

/// column-major part arrays of a matrix given by its entries, as `Problem::jacobian` returns them
fn matrix(n: usize, a: impl Fn(usize, usize) -> DD) -> (Vec<Vec<f64>>, usize) {
    let ld = ld_for(n);
    let mut c = vec![vec![0.0; ld * n]; 2];
    for j in 0..n {
        for i in 0..n {
            let v = a(i, j);
            (c[0][j * ld + i], c[1][j * ld + i]) = (v.hi, v.lo);
        }
    }
    (c, ld)
}

/// Newton's method to max |F| <= tol from z: theta_0, or why it did not converge. Its steps are added to `steps`.
fn solved(pr: &impl Problem<Double>, z: &mut Vec<Vec<f64>>, tol: f64, steps: &mut usize) -> Result<f64, String> {
    let opts = NewtonOpts {
        tol,
        par: false,
        ..Default::default()
    };
    let rep = newton::<Double, _>(pr, z, &opts)?;
    *steps += rep.scale.len();
    if !rep.converged {
        return Err(format!("Newton: {:?}", rep.stop));
    }
    Ok(rep.theta.first().copied().unwrap_or(0.0))
}

// ---------------------------------------------------------------------------------------------------------------------
// planted polynomials

const N: usize = 5;

/// The branch z_i(p) = sum_(d <= deg) c_id p^d, whose solve writes the solution and gives `theta` times the prediction's
/// error as Newton's contraction, NaN past `lost`. The check takes every point, or refuses those past `wall`.
struct Poly {
    deg: usize,
    wall: f64,
    theta: f64,
    lost: f64,
}

/// c_id, from 1/7 to 5/7
fn coef(i: usize, d: usize) -> DD {
    dd(1.0 + ((7 * i + 3 * d) % 5) as f64) / dd(7.0)
}

impl Poly {
    fn at<P: Precision<Native>>(&self, p: DD) -> Vec<Vec<f64>> {
        let v: Vec<P::Scalar> = (0..N)
            .map(|i| {
                (0..=self.deg)
                    .rev()
                    .fold(P::ZERO, |s, d| s * P::from_dd(p) + P::from_dd(coef(i, d)))
            })
            .collect();
        (0..P::PARTS)
            .map(|q| v.iter().map(|&x| P::part(x, q)).collect())
            .collect()
    }

    fn hist<P: Precision<Native>>(&self, ps: &[f64]) -> Vec<Point> {
        ps.iter()
            .map(|&p| Point {
                p: dd(p),
                z: self.at::<P>(dd(p)),
            })
            .collect()
    }
}

impl<P: Precision<Native>> Walk<P> for Poly {
    fn solve(&mut self, p: DD, z: &mut Vec<Vec<f64>>) -> Result<f64, String> {
        let pred = std::mem::replace(z, self.at::<P>(p));
        if p.hi > self.lost {
            return Ok(f64::NAN);
        }
        Ok(self.theta * Walk::<P>::distance(self, &pred, z))
    }
    fn check(&mut self, _hist: &mut [Point], new: &mut Point, _err: f64) -> Result<Verdict, String> {
        if new.p.hi > self.wall {
            return Ok(Verdict::Refuse("past the wall".into()));
        }
        Ok(Verdict::Take)
    }
}

fn poly(deg: usize) -> Poly {
    Poly {
        deg,
        wall: f64::INFINITY,
        theta: 0.0,
        lost: f64::INFINITY,
    }
}

/// the largest error of the predictor of `order` over steps of 1/8 along the cubic branch, from `order` points of
/// unequal steps below 1/2
fn cubic_err<P: Precision<Native>>(order: usize) -> f64 {
    let mut b = poly(3);
    let mut hist = b.hist::<P>(&[0.0, 0.0625, 0.375, 0.5][4 - order..]);
    let opts = WalkOpts {
        order,
        step: 0.125,
        step_min: 0.125,
        step_max: 0.125,
        ..Default::default()
    };
    let rep = walk::<P, _>(&mut b, &mut hist, dd(2.0), &opts).unwrap();
    assert!(rep.reached() && rep.taken.len() == 12);
    rep.taken.iter().map(|t| t.err).fold(0.0, nan_max)
}

/// Pass, written before the first run: through four points of a cubic branch the walk predicts every solution to
/// 1e-29 in double-double and 1e-61 in quad-double (|z| up to 10, steps of 1/8). The control: the predictor through
/// three points misses by more than 1e-4.
#[test]
fn predictor_is_exact_on_a_cubic_branch() {
    let (d, q, c) = (cubic_err::<Double>(4), cubic_err::<Quad>(4), cubic_err::<Double>(3));
    println!("four points: double-double {d:.2e}, quad-double {q:.2e}; control, three points {c:.2e}");
    assert!(d <= 1e-29 && q <= 1e-61);
    assert!(c > 1e-4, "control did not fire");
}

/// [no error above the target, the error of each step from the 12th on at least 0.95 of it] of a walk on the quartic
/// branch from steps of 1/1024 with the longest step `step_max`, the target 1e-6 set for the error, or with `newton`
/// for a contraction of 1e5 times the error
fn law(step_max: f64, newton: bool) -> ([bool; 2], Report) {
    let mut b = poly(4);
    b.theta = if newton { 1e5 } else { 0.0 };
    let u = 1.0 / 1024.0;
    let mut hist = b.hist::<Double>(&[0.0, u, 2.0 * u, 3.0 * u]);
    let opts = WalkOpts {
        step: u,
        step_min: 2f64.powi(-20),
        step_max,
        err_target: if newton { 1.0 } else { 1e-6 },
        theta_target: 0.1,
        ..Default::default()
    };
    let rep = walk::<Double, _>(&mut b, &mut hist, dd(2.0), &opts).unwrap();
    assert!(rep.reached() && rep.refused.is_empty());
    let r = |t: &Taken| t.err / 1e-6;
    let n = rep.taken.len();
    // the last step is cut at p = 2
    let settled = rep.taken[12..n - 1].iter().all(|t| r(t) >= 0.95);
    ([rep.taken.iter().all(|t| r(t) <= 1.0 + 1e-9), settled], rep)
}

/// On a quartic branch the error of the predictor through four points is C prod (p - p_i) with C constant, so the step
/// law is exact. Pass, written before the first run: from steps 20 times too short, no step's error exceeds the
/// target 1e-6, the growing ones among them, and from the 12th on every error is at least 0.95 of it. The rule h
/// (target / err)^(1/4), which takes the steps for equal, overshoots while they grow. The same holds when the target is
/// one for Newton's contraction, 0.1 at that error. The control: steps held at 1/256 stay below the band.
#[test]
fn step_law_meets_the_target_on_a_quartic_branch() {
    let (ok, rep) = law(1.0, false);
    let errs: Vec<String> = rep.taken.iter().map(|t| format!("{:.3}", t.err / 1e-6)).collect();
    println!("{} steps, err / target: {} ...", rep.taken.len(), errs[..12].join(" "));
    assert_eq!(ok, [true; 2]);
    assert_eq!(law(1.0, true).0, [true; 2]);
    let held = law(1.0 / 256.0, false).0;
    assert_eq!(held, [true, false], "control did not fire");
}

/// A check that refuses every point past p = 1.3. Pass, written before the first run: the walk to 2 does not reach
/// it, ends within one smallest step (1/4096) below 1.3, and says there and why; the steps it took and refused are
/// whole multiples of the smallest, and the step after a point that took a refusal is not longer. The control: with the
/// wall at 3 the walk reaches 2, and the same check of its end fails.
#[test]
fn a_refusal_ends_the_walk_with_its_place_and_reason() {
    let unit = 1.0 / 4096.0;
    let go = |wall: f64| {
        let mut b = Poly { wall, ..poly(4) };
        let mut hist = b.hist::<Double>(&[0.0]);
        let rep = walk::<Double, _>(&mut b, &mut hist, dd(2.0), &WalkOpts::default()).unwrap();
        (rep, hist)
    };
    let says = |rep: &Report| match &rep.end {
        End::StepTooSmall { p, step_min, why } => {
            !rep.reached() && *step_min == unit && p.hi <= 1.3 && p.hi > 1.3 - unit && why == "past the wall"
        }
        _ => false,
    };
    let (rep, hist) = go(1.3);
    println!("{}", rep.end);
    assert!(says(&rep));
    let text = rep.end.to_string();
    assert!(text.contains("past the wall") && text.contains(&hist[hist.len() - 1].p.hi.to_string()));
    let steps = rep
        .taken
        .iter()
        .map(|t| t.step)
        .chain(rep.refused.iter().map(|r| r.step));
    assert!(steps.into_iter().all(|h| (h / unit).fract() == 0.0));
    let after: Vec<&Taken> = rep.taken.iter().filter(|t| t.refused > 0).collect();
    assert!(!after.is_empty() && after.iter().all(|t| t.next <= t.step));
    assert_eq!(rep.refused.last().unwrap().step, unit);
    let (far, _) = go(3.0);
    assert!(far.reached() && !says(&far), "control did not fire");
}

/// A solve whose contraction is NaN past p = 1.3, its solution finite. With no target of the error (the default) the
/// step law would take the longest step after it. Pass: no point past 1.3 is taken, and the walk says that the
/// contraction was NaN. The control is the same walk without the NaN, which reaches 2.
#[test]
fn a_contraction_that_is_not_a_number_refuses_the_step() {
    let go = |lost: f64| {
        let mut b = Poly { lost, ..poly(4) };
        let mut hist = b.hist::<Double>(&[0.0]);
        walk::<Double, _>(&mut b, &mut hist, dd(2.0), &WalkOpts::default()).unwrap()
    };
    let rep = go(1.3);
    println!("{}", rep.end);
    assert!(matches!(&rep.end, End::StepTooSmall { p, why, .. } if p.hi <= 1.3 && why.contains("NaN")));
    assert!(rep.taken.iter().all(|t| t.p.hi <= 1.3 && t.theta.is_finite()));
    assert!(go(f64::INFINITY).reached(), "control did not fire");
}

/// Each point is solved twice, and past p = 1.3 the second solve leaves a NaN in the state's last part alone. Pass: the
/// walk stops below 1.3 and says that the solution was not finite. The control, without the NaN, reaches 2.
#[test]
fn a_nan_in_a_lower_part_of_a_later_solve_refuses_the_step() {
    struct Twice {
        b: Poly,
        lost: f64,
        /// the solves at the present parameter, 1 or 2
        solved: usize,
    }
    impl Walk<Quad> for Twice {
        fn solve(&mut self, p: DD, z: &mut Vec<Vec<f64>>) -> Result<f64, String> {
            self.solved = self.solved % 2 + 1;
            let theta = Walk::<Quad>::solve(&mut self.b, p, z)?;
            if self.solved == 2 && p.hi > self.lost {
                z[3][0] = f64::NAN;
            }
            Ok(theta)
        }
        fn check(&mut self, _: &mut [Point], _: &mut Point, _: f64) -> Result<Verdict, String> {
            Ok(if self.solved == 1 {
                Verdict::Again
            } else {
                Verdict::Take
            })
        }
    }
    let go = |lost: f64| {
        let mut w = Twice {
            b: poly(2),
            lost,
            solved: 0,
        };
        let mut hist = w.b.hist::<Quad>(&[0.0]);
        walk::<Quad, _>(&mut w, &mut hist, dd(2.0), &WalkOpts::default()).unwrap()
    };
    let rep = go(1.3);
    println!("{}", rep.end);
    assert!(matches!(&rep.end, End::StepTooSmall { p, why, .. } if p.hi <= 1.3 && why.contains("not finite")));
    assert!(go(f64::INFINITY).reached(), "control did not fire");
}

/// A next step is at least half the last one, also where the last is an odd multiple of the smallest: from a step of
/// three units with a contraction far above the target it is two units, not one
#[test]
fn a_step_shrinks_by_half_at_most() {
    let mut b = Poly { theta: 1e9, ..poly(2) };
    let mut hist = b.hist::<Double>(&[0.0]);
    let opts = WalkOpts {
        order: 1,
        step: 0.75,
        step_min: 0.25,
        ..Default::default()
    };
    let rep = walk::<Double, _>(&mut b, &mut hist, dd(8.0), &opts).unwrap();
    assert_eq!((rep.taken[0].step, rep.taken[0].next), (0.75, 0.5));
    assert!(rep.taken.iter().all(|t| t.next >= 0.5 * t.step));
}

/// A branch whose steps end where the function says
struct Land(Poly, fn(DD) -> DD);

impl Walk<Double> for Land {
    fn solve(&mut self, p: DD, z: &mut Vec<Vec<f64>>) -> Result<f64, String> {
        Walk::<Double>::solve(&mut self.0, p, z)
    }
    fn land(&self, p: DD) -> DD {
        self.1(p)
    }
    fn check(&mut self, hist: &mut [Point], new: &mut Point, err: f64) -> Result<Verdict, String> {
        Walk::<Double>::check(&mut self.0, hist, new, err)
    }
}

/// Steps of 0.0025 down from 3.0475, each ending at the double of its decimal. Pass: every point taken, and the
/// history's, is that double with no lower part, and the walk reaches 3. The control is the same walk without `land`,
/// whose parameters keep the rounding of 0.0025 and of 3.0475: most are not those doubles.
#[test]
fn a_step_lands_on_the_double_of_its_decimal() {
    let opts = WalkOpts {
        step: 0.0025,
        step_min: 0.0025,
        step_max: 0.0025,
        ..Default::default()
    };
    let go = |land: fn(DD) -> DD| {
        let mut b = Land(poly(2), land);
        let mut hist = b.0.hist::<Double>(&[3.0475]);
        let rep = walk::<Double, _>(&mut b, &mut hist, dd(3.0), &opts).unwrap();
        assert!(rep.reached() && rep.taken.len() == 19);
        let decimal = |i: usize| format!("{:.4}", 3.0475 - 0.0025 * (i + 1) as f64).parse().unwrap();
        let hits = |ps: Vec<DD>, from: usize| {
            let on = |(i, p): (usize, &DD)| (p.hi, p.lo) == (decimal(from + i), 0.0);
            ps.iter().enumerate().filter(|&(i, p)| on((i, p))).count()
        };
        let n = hist.len();
        (
            hits(rep.taken.iter().map(|t| t.p).collect(), 0),
            hits(hist.iter().map(|pt| pt.p).collect(), 19 - n) == n,
        )
    };
    assert_eq!(go(|p| dd((p.hi * 1e12).round() / 1e12)), (19, true));
    let (on, all) = go(|p| p);
    println!("without land {on} of 19 points are the doubles of their decimals");
    assert!(on < 10 && !all, "control did not fire");
}

/// A refused step of two units that landed a little short is halved to one unit, not to none: from 0 the walk takes the
/// point at one unit before the wall at one and a half ends it
#[test]
fn a_refused_step_that_landed_short_is_halved() {
    let wall = 0.375;
    let mut b = Land(Poly { wall, ..poly(2) }, |p| p - dd(1e-9));
    let mut hist = b.0.hist::<Double>(&[0.0]);
    let opts = WalkOpts {
        step: 0.5,
        step_min: 0.25,
        ..Default::default()
    };
    let rep = walk::<Double, _>(&mut b, &mut hist, dd(8.0), &opts).unwrap();
    assert!(!rep.reached());
    assert_eq!(rep.taken.iter().map(|t| t.p.hi).collect::<Vec<_>>(), [0.25 - 1e-9]);
}

/// A step that lands on the last point, behind it, past the walk's end or on NaN is an error, which names the place.
/// The control: the walk that lands a little short of each step's end reaches its own.
#[test]
fn a_step_that_lands_outside_the_walk_is_an_error() {
    let go = |land: fn(DD) -> DD| {
        let mut b = Land(poly(2), land);
        let mut hist = b.0.hist::<Double>(&[0.0]);
        walk::<Double, _>(&mut b, &mut hist, dd(1.0), &WalkOpts::default())
    };
    assert!(go(|p| p - dd(1e-9)).unwrap().reached(), "control did not fire");
    let faults: [fn(DD) -> DD; 4] = [|_| dd(0.0), |_| dd(-1.0), |_| dd(1.5), |_| dd(f64::NAN)];
    for land in faults {
        let e = go(land).unwrap_err();
        // the first step, before a point is taken there
        assert!(e.contains("from p = 0 landed at"), "{e}");
    }
}

/// A step that lands on the walk's end ends it there: from 0 with steps of a quarter, one that lands on 1 is the only one.
/// Where that point is refused, the halving counts the step's one unit, not the four it landed on, and ends the walk.
#[test]
fn a_step_that_lands_on_the_walks_end_ends_it() {
    let opts = WalkOpts {
        step: 0.25,
        step_min: 0.25,
        ..Default::default()
    };
    let go = |wall: f64| {
        let mut b = Land(Poly { wall, ..poly(2) }, |_| dd(1.0));
        let mut hist = b.0.hist::<Double>(&[0.0]);
        walk::<Double, _>(&mut b, &mut hist, dd(1.0), &opts).unwrap()
    };
    let rep = go(2.0);
    assert!(rep.reached());
    assert_eq!(
        rep.taken.iter().map(|t| (t.p.hi, t.step)).collect::<Vec<_>>(),
        [(1.0, 1.0)]
    );
    let rep = go(0.5);
    assert!(matches!(rep.end, End::StepTooSmall { .. }) && rep.taken.is_empty() && rep.refused.len() == 1);
}

/// The settings and histories the walk rejects: a history that runs against the direction of travel, an empty one,
/// a smallest step above the longest or below 2^-52 of it, a NaN target, and states of different lengths, as a change of grid that moves
/// only the last state leaves them. The control: the same walk without the fault runs.
#[test]
fn faulty_calls_are_errors() {
    struct Half(Poly);
    impl Walk<Double> for Half {
        fn solve(&mut self, p: DD, z: &mut Vec<Vec<f64>>) -> Result<f64, String> {
            Walk::<Double>::solve(&mut self.0, p, z)
        }
        fn check(&mut self, _: &mut [Point], _: &mut Point, _: f64) -> Result<Verdict, String> {
            Ok(Verdict::Take)
        }
        fn taken(&mut self, hist: &mut [Point], _: &Taken) -> Result<bool, String> {
            for q in &mut hist.last_mut().unwrap().z {
                q.push(0.0);
            }
            Ok(true)
        }
    }
    let run = |ps: &[f64], opts: WalkOpts| {
        let mut b = poly(2);
        let mut hist = b.hist::<Double>(ps);
        walk::<Double, _>(&mut b, &mut hist, dd(1.0), &opts)
    };
    let d = WalkOpts::default();
    assert!(run(&[0.0, 0.25], d).unwrap().reached(), "control did not fire");
    assert!(run(&[0.25, 0.0], d).is_err());
    assert!(run(&[], d).is_err());
    assert!(run(&[0.0], WalkOpts { step_min: 2.0, ..d }).is_err());
    let tiny = |step_min| WalkOpts {
        step: 1.0,
        step_min,
        ..d
    };
    assert!(run(&[0.0], tiny(2f64.powi(-64))).is_err());
    assert!(run(&[0.0], tiny(2f64.powi(-52))).unwrap().reached());
    assert!(run(
        &[0.0],
        WalkOpts {
            err_target: f64::NAN,
            ..d
        }
    )
    .is_err());
    let mut hist = poly(2).hist::<Double>(&[0.0, 0.25]);
    let e = walk::<Double, _>(&mut Half(poly(2)), &mut hist, dd(1.0), &d).unwrap_err();
    assert!(e.contains("moves every state"), "{e}");
}

// ---------------------------------------------------------------------------------------------------------------------
// Bratu's problem

/// u'' + p e^u = 0, u(0) = u(1) = 0 (Bratu), collocated at the n - 1 interior Chebyshev points in double-double. Its
/// solutions are u = -2 ln(cosh((x - 1/2) t / 2) / cosh(t / 4)) with t = (2 p)^(1/2) cosh(t / 4): two for p < p_c =
/// 3.5138307191, one at the fold p_c. `gain` scales the e^u of the equations, 1 for the true ones.
struct Bratu {
    x: Vec<DD>,
    d2: Vec<Vec<DD>>,
    gain: DD,
    /// the Newton steps of every solve
    steps: usize,
}

const FOLD: f64 = 3.513830719125;

fn cosh(x: DD) -> DD {
    (x.exp() + (-x).exp()).mul_f(0.5)
}

impl Bratu {
    fn new(n: usize) -> Self {
        let x: Vec<DD> = (0..=n)
            .map(|j| (DD::ONE - (DD::TWO_PI.mul_f(0.5 * j as f64) / dd(n as f64)).sin_cos().1).mul_f(0.5))
            .collect();
        let w = |j: usize| (if j.is_multiple_of(2) { 1.0 } else { -1.0 }) * (if j == 0 || j == n { 0.5 } else { 1.0 });
        let mut d = vec![vec![DD::ZERO; n + 1]; n + 1];
        for i in 0..=n {
            for j in 0..=n {
                if i != j {
                    d[i][j] = dd(w(j) / w(i)) / (x[i] - x[j]);
                    d[i][i] = d[i][i] - d[i][j];
                }
            }
        }
        let d2 = (1..n)
            .map(|i| {
                (1..n)
                    .map(|j| (0..=n).fold(DD::ZERO, |s, k| s + d[i][k] * d[k][j]))
                    .collect()
            })
            .collect();
        Bratu {
            x: x[1..n].to_vec(),
            d2,
            gain: DD::ONE,
            steps: 0,
        }
    }

    /// the solution at p from t = (2 p)^(1/2) cosh(t / 4), its smaller root or its larger, by Newton's method in t
    fn exact(&self, p: DD, upper: bool) -> Vec<DD> {
        let s = p.mul_f(2.0).sqrt();
        let mut t = dd(if upper { 12.0 } else { 0.0 });
        for _ in 0..60 {
            let q = t.mul_f(0.25);
            let sinh = (q.exp() - (-q).exp()).mul_f(0.5);
            t = t - (t - s * cosh(q)) / (DD::ONE - s * sinh.mul_f(0.25));
        }
        let c = cosh(t.mul_f(0.25));
        self.x
            .iter()
            .map(|&x| (c / cosh((x - dd(0.5)) * t.mul_f(0.5))).ln().mul_f(2.0))
            .collect()
    }
}

impl Family<Double> for Bratu {
    fn len(&self) -> usize {
        self.x.len()
    }
    fn residual_at(&self, z: &[&[f64]], p: DD, _par: bool) -> Result<Vec<DD>, String> {
        let u = values(z);
        Ok(self
            .d2
            .iter()
            .zip(&u)
            .map(|(row, &ui)| row.iter().zip(&u).fold(DD::ZERO, |s, (&a, &b)| s + a * b) + p * self.gain * ui.exp())
            .collect())
    }
    fn jacobian_at(&self, z: &[&[f64]], p: DD, _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        let u = values(z);
        Ok(matrix(u.len(), |i, j| {
            if i == j {
                self.d2[i][j] + p * self.gain * u[i].exp()
            } else {
                self.d2[i][j]
            }
        }))
    }
    fn dp_at(&self, z: &[&[f64]], _p: DD, _par: bool) -> Result<Vec<DD>, String> {
        Ok(values(z).iter().map(|u| self.gain * u.exp()).collect())
    }
}

impl Walk<Double> for Bratu {
    fn solve(&mut self, p: DD, z: &mut Vec<Vec<f64>>) -> Result<f64, String> {
        let mut steps = 0;
        let r = solved(&AtParam { fam: &*self, p }, z, 1e-22, &mut steps);
        self.steps += steps;
        r
    }
    fn check(&mut self, _hist: &mut [Point], _new: &mut Point, _err: f64) -> Result<Verdict, String> {
        Ok(Verdict::Take)
    }
}

/// a walk of Bratu's problem from u = 0 at p = 0, steered by Newton's contraction
fn bratu(b: &mut Bratu, to: f64) -> (Report, Vec<Point>) {
    bratu_with(b, to, &WalkOpts::default())
}

fn bratu_with(b: &mut Bratu, to: f64, opts: &WalkOpts) -> (Report, Vec<Point>) {
    let mut hist = vec![Point {
        p: DD::ZERO,
        z: vec![vec![0.0; b.x.len()]; 2],
    }];
    let rep = walk::<Double, _>(b, &mut hist, dd(to), opts).unwrap();
    (rep, hist)
}

/// Pass, written before the first run: from u = 0 at p = 0 the walk reaches p = 3.4 on 48 Chebyshev intervals, and its
/// last four states are the smaller solution to 1e-20. The controls: the larger solution at 3.4 is off by more
/// than 0.1, and the walk of the equations with e^u scaled by 1 + 1e-15 fails the 1e-20.
#[test]
fn walk_follows_bratus_branch() {
    let mut b = Bratu::new(48);
    let (rep, hist) = bratu(&mut b, 3.4);
    let e = hist
        .iter()
        .map(|pt| off(&pt.z, &b.exact(pt.p, false)))
        .fold(0.0, nan_max);
    println!(
        "{} points, {} refused, error {e:.2e}",
        rep.taken.len(),
        rep.refused.len()
    );
    assert!(rep.reached() && hist.len() == 4 && hist[3].p.hi == 3.4 && e <= 1e-20);
    let other = off(&hist[3].z, &b.exact(dd(3.4), true));
    b.gain = DD::new(1.0, 1e-17) + dd(1e-15);
    let (_, wrong) = bratu(&mut b, 3.4);
    let c = off(&wrong[3].z, &b.exact(dd(3.4), false));
    println!("controls: the larger solution off by {other:.2e}, equations off by 1e-15 give {c:.2e}");
    assert!(other > 0.1 && c > 1e-20, "control did not fire");
}

/// The cost of the walk of Bratu's problem to p = 3.4 in Newton steps, refused solves among them. Pass, written before the
/// first run: steered by Newton's contraction (0.125) it costs less than steered by a prediction's error of 1e-5,
/// and its predictions are the worse ones: the largest is off by more than 1e-5.
#[test]
fn contraction_steers_to_fewer_newton_steps() {
    let cost = |opts: &WalkOpts| {
        let mut b = Bratu::new(48);
        let (rep, _) = bratu_with(&mut b, 3.4, opts);
        assert!(rep.reached());
        let worst = rep.taken.iter().map(|t| t.err).fold(0.0, nan_max);
        println!(
            "{} points, {} refused, {} Newton steps, largest error {worst:.1e}",
            rep.taken.len(),
            rep.refused.len(),
            b.steps
        );
        (b.steps, worst)
    };
    let by_theta = cost(&WalkOpts::default());
    let by_err = cost(&WalkOpts {
        err_target: 1e-5,
        ..Default::default()
    });
    assert!(by_theta.0 < by_err.0 && by_theta.1 > 1e-5);
}

/// Three states of a quartic branch, 4 and 2 apart, as the start of a walk with steps of 1/32 and the contraction 100
/// times the prediction's error. The first prediction, through the three alone, has a contraction so far above the target
/// that the law would shorten the step, which one more point makes needless. Pass, written before the first run: the
/// steps never shrink, and they reach the longest, 1/16, by the fifth point. The control: with the contraction 1e5
/// times the error they shrink.
#[test]
fn widely_spaced_first_states_do_not_shorten_the_steps() {
    let step = 0.03125;
    let steps = |theta: f64| {
        let mut b = Poly { theta, ..poly(4) };
        let mut hist = b.hist::<Double>(&[-6.0, -2.0, 0.0]);
        let opts = WalkOpts {
            step,
            step_max: 0.0625,
            ..Default::default()
        };
        let rep = walk::<Double, _>(&mut b, &mut hist, dd(4.0), &opts).unwrap();
        assert!(rep.reached());
        let h: Vec<f64> = rep.taken.iter().map(|t| t.next).collect();
        println!(
            "theta_0 {:.2} first, next steps {:?}",
            rep.taken[0].theta,
            &h[..h.len().min(8)]
        );
        assert!(rep.taken[0].theta > opts.theta_target);
        (
            h.iter().fold((true, step), |a, &x| (a.0 && x >= a.1, x)).0,
            h[4] == 0.0625,
        )
    };
    assert_eq!(steps(100.0), (true, true));
    assert_ne!(steps(1e5), (true, true), "control did not fire");
}

/// Pass, written before the first run: asked for p = 4, past the fold at 3.51383, the walk does not reach it and says
/// so: it ends on a refused smallest step (1/4096), at a point below the fold and within four smallest steps of it,
/// with Newton's stop as the reason. Pseudo-arclength continuation from that point passes the fold and comes back to a
/// p below 3.4 on the larger solution, to 1e-6 at the solution for its p. The controls: the walk to 3.4 reaches it, so the
/// check of the end fails, and the smaller solution at arclength's last p is off by more than 0.1.
#[test]
fn walk_stops_at_a_fold_that_arclength_passes() {
    let stops = |rep: &Report| match &rep.end {
        End::StepTooSmall { p, step_min, why } => {
            !rep.reached() && p.hi < FOLD && p.hi > FOLD - 4.0 * step_min && why.starts_with("Newton")
        }
        _ => false,
    };
    let mut b = Bratu::new(48);
    let (rep, hist) = bratu(&mut b, 4.0);
    println!("{}; {} points, {} refused", rep.end, rep.taken.len(), rep.refused.len());
    assert!(stops(&rep));
    let (near, _) = bratu(&mut b, 3.4);
    assert!(near.reached() && !stops(&near), "control did not fire");

    let from = &hist[hist.len() - 1];
    let ex = |b: &arclength::Bordered<'_, Double, Bratu>, w: &[&[f64]]| exact::<Double, _>(b, w, false);
    let start = arclength::start::<Double, _, _>(&b, &parts(&from.z), from.p, 1.0, false, ex).unwrap();
    let opts = ArcOpts {
        ds: 0.01,
        newton: NewtonOpts {
            tol: 1e-22,
            par: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let path = arclength::continuation::<Double, _, _>(&b, start, &opts, ex, |pt| pt.p.hi < 3.4).unwrap();
    let end = &path.points[path.points.len() - 1];
    let (up, low) = (off(&end.z, &b.exact(end.p, true)), off(&end.z, &b.exact(end.p, false)));
    println!(
        "arclength: {} points, folds {:?}, p {}, off the larger solution by {up:.2e}, the smaller by {low:.2e}",
        path.points.len(),
        path.folds,
        end.p.hi
    );
    assert!(path.folds.len() == 1 && end.p.hi < 3.4 && up <= 1e-6);
    assert!(low > 0.1, "control did not fire");
}

// ---------------------------------------------------------------------------------------------------------------------
// the Poisson kernel

/// The periodic problem u' = -2 q sin(t) / (1 - q^2) u^2, u(0) = (1 + q) / (1 - q), with q = 1 - p, collocated at an odd
/// number of equispaced points in double-double. Its solution is the Poisson kernel (1 - q^2) / (1 - 2 q cos t + q^2) = 1 +
/// 2 sum q^k cos(k t), so u = 1 at p = 1, and its harmonics fall as q^k: a smaller p needs more points. The check moves
/// the walk to the next size of `sizes` when the top quarter of the harmonics holds one above `bar` times the largest,
/// and stops it after the last size. It refuses a point whose prediction was off by more than `jump`.
struct Kernel {
    sizes: Vec<usize>,
    bar: f64,
    jump: f64,
    size: usize,
    sin: Vec<DD>,
    d: Vec<Vec<DD>>,
    /// the point's history and next step at every point taken, as a caller saves them
    saved: Vec<(Vec<Point>, f64)>,
    /// the largest max |F| of a point taken, on the grid it was taken on
    residual: f64,
}

/// the solve's tolerance on max |F|
const TOL: f64 = 1e-24;

/// sin and cos of 2 pi j / n
fn turn(j: usize, n: usize) -> (DD, DD) {
    (DD::TWO_PI.mul_f((j % n) as f64) / dd(n as f64)).sin_cos()
}

/// the cosine and sine coefficients of harmonics 0..=(n - 1) / 2 of u on n (odd) equispaced points
fn harmonics(u: &[DD]) -> Vec<(DD, DD)> {
    let n = u.len();
    (0..=n / 2)
        .map(|k| {
            let s = u.iter().enumerate().fold((DD::ZERO, DD::ZERO), |a, (j, &v)| {
                let (s, c) = turn(j * k, n);
                (a.0 + v * c, a.1 + v * s)
            });
            let f = dd(if k == 0 { 1.0 } else { 2.0 }) / dd(n as f64);
            (s.0 * f, s.1 * f)
        })
        .collect()
}

/// u's trigonometric interpolant on n points
fn regrid(z: &[Vec<f64>], n: usize) -> Vec<Vec<f64>> {
    let h = harmonics(&values(&parts(z)));
    let v: Vec<DD> = (0..n)
        .map(|j| {
            h.iter().enumerate().fold(DD::ZERO, |a, (k, &(c, s))| {
                let (sj, cj) = turn(j * k, n);
                a + c * cj + s * sj
            })
        })
        .collect();
    state(&v)
}

fn kernel(n: usize, p: DD) -> Vec<DD> {
    let q = DD::ONE - p;
    (0..n)
        .map(|j| (DD::ONE - q * q) / (DD::ONE - (q * turn(j, n).1).mul_f(2.0) + q * q))
        .collect()
}

impl Kernel {
    fn new(sizes: &[usize], bar: f64) -> Self {
        let mut k = Kernel {
            sizes: sizes.to_vec(),
            bar,
            jump: f64::INFINITY,
            size: 0,
            sin: vec![],
            d: vec![],
            saved: vec![],
            residual: 0.0,
        };
        k.set(sizes[0]);
        k
    }

    fn set(&mut self, n: usize) {
        self.size = n;
        self.sin = (0..n).map(|j| turn(j, n).0).collect();
        // 1 / (2 sin((t_i - t_j) / 2)), with the sign (-1)^(i - j)
        let half = |i: usize, j: usize| {
            let (a, s) = if i > j { (i - j, 1.0) } else { (j - i, -1.0) };
            let x = (DD::TWO_PI.mul_f(0.5 * a as f64) / dd(n as f64)).sin_cos().0;
            dd(if a.is_multiple_of(2) { 0.5 } else { -0.5 } * s) / x
        };
        self.d = (0..n)
            .map(|i| (0..n).map(|j| if i == j { DD::ZERO } else { half(i, j) }).collect())
            .collect();
    }
}

/// The kernel's equations at one p
struct At<'a> {
    k: &'a Kernel,
    q: DD,
}

impl At<'_> {
    /// 2 q sin(t_i) / (1 - q^2)
    fn g(&self, i: usize) -> DD {
        (self.q * self.k.sin[i]).mul_f(2.0) / (DD::ONE - self.q * self.q)
    }
}

impl Problem<Double> for At<'_> {
    fn len(&self) -> usize {
        self.k.size
    }
    fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<DD>, String> {
        let u = values(z);
        Ok((0..u.len())
            .map(|i| {
                if i == 0 {
                    u[0] - (DD::ONE + self.q) / (DD::ONE - self.q)
                } else {
                    self.k.d[i].iter().zip(&u).fold(DD::ZERO, |s, (&a, &b)| s + a * b) + self.g(i) * u[i] * u[i]
                }
            })
            .collect())
    }
    fn jacobian(&self, z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        let u = values(z);
        Ok(matrix(u.len(), |i, j| match (i, j) {
            (0, 0) => DD::ONE,
            (0, _) => DD::ZERO,
            _ if i == j => (self.g(i) * u[i]).mul_f(2.0),
            _ => self.k.d[i][j],
        }))
    }
}

impl Walk<Double> for Kernel {
    fn solve(&mut self, p: DD, z: &mut Vec<Vec<f64>>) -> Result<f64, String> {
        solved(
            &At {
                k: self,
                q: DD::ONE - p,
            },
            z,
            TOL,
            &mut 0,
        )
    }
    fn check(&mut self, hist: &mut [Point], new: &mut Point, err: f64) -> Result<Verdict, String> {
        if err > self.jump {
            return Ok(Verdict::Refuse(format!("the prediction was off by {err:.1e}")));
        }
        let h = harmonics(&values(&parts(&new.z)));
        let size = |r: &[(DD, DD)]| r.iter().map(|c| c.0.hi.hypot(c.1.hi)).fold(0.0, nan_max);
        let top = size(&h[3 * h.len() / 4..]) / size(&h);
        if top <= self.bar {
            return Ok(Verdict::Take);
        }
        let Some(&n) = self.sizes.iter().find(|&&n| n > self.size) else {
            return Ok(Verdict::Stop(format!(
                "the top harmonics {top:.1e} on {} points",
                self.size
            )));
        };
        self.set(n);
        for pt in hist.iter_mut().chain([new]) {
            pt.z = regrid(&pt.z, n);
        }
        Ok(Verdict::Again)
    }
    fn taken(&mut self, hist: &mut [Point], at: &Taken) -> Result<bool, String> {
        self.saved.push((hist.to_vec(), at.next));
        let pr = At {
            k: self,
            q: DD::ONE - at.p,
        };
        let f = pr.residual(&parts(&hist[hist.len() - 1].z), false)?;
        self.residual = nan_max(self.residual, max_abs::<Double>(&f));
        Ok(true)
    }
}

const SIZES: [usize; 6] = [33, 49, 65, 97, 129, 193];

/// a walk of the kernel's problem from u = 1 at p = 1 down to `to`: the walker, the report, the last points, and the
/// largest error of a point taken
fn descend(sizes: &[usize], bar: f64, jump: f64, to: f64, opts: &WalkOpts) -> (Kernel, Report, Vec<Point>, f64) {
    let mut k = Kernel::new(sizes, bar);
    k.jump = jump;
    let mut hist = vec![Point {
        p: DD::ONE,
        z: state(&vec![DD::ONE; sizes[0]]),
    }];
    let rep = walk::<Double, _>(&mut k, &mut hist, dd(to), opts).unwrap();
    let e = k
        .saved
        .iter()
        .map(|(h, _)| {
            let pt = &h[h.len() - 1];
            off(&pt.z, &kernel(pt.z[0].len(), pt.p))
        })
        .fold(0.0, nan_max);
    (k, rep, hist, e)
}

/// Pass, written before the first run: with the check, a bar of 1e-9 on the top quarter of the harmonics, the walk from
/// p = 1 reaches p = 0.3, passes through every size from 33 to 193 points, and every point it takes is the kernel to 1e-9
/// and solves the equations of its own grid to the solve's tolerance, 1e-24. Interpolated from 49 points to 65 and not
/// solved again, a point fails that.
/// The controls: a check that always passes (an infinite bar) stays at 33 points and misses the kernel by more than
/// 1e-4; without the sizes above 65 the walk does not reach 0.3, and says that the harmonics on 65 points stopped it.
#[test]
fn grid_grows_with_the_branch() {
    let opts = WalkOpts {
        err_target: 1e-5,
        ..Default::default()
    };
    let (k, rep, _, e) = descend(&SIZES, 1e-9, f64::INFINITY, 0.3, &opts);
    let mut seen: Vec<usize> = k.saved.iter().map(|(h, _)| h[h.len() - 1].z[0].len()).collect();
    seen.dedup();
    let coarse = k
        .saved
        .iter()
        .map(|(h, _)| &h[h.len() - 1])
        .find(|pt| pt.z[0].len() == 49)
        .unwrap();
    let mut finer = Kernel::new(&[65], 1e-9);
    let moved = Point {
        p: coarse.p,
        z: regrid(&coarse.z, 65),
    };
    let at = Taken {
        p: moved.p,
        step: 0.0,
        points: 0,
        err: 0.0,
        theta: 0.0,
        refused: 0,
        next: 0.0,
    };
    finer.taken(&mut [moved], &at).unwrap();
    println!(
        "{} points on {seen:?}, error {e:.2e}, max |F| {:.2e}; control, a point only moved to 65 points {:.2e}",
        rep.taken.len(),
        k.residual,
        finer.residual
    );
    assert!(rep.reached() && seen == SIZES && e <= 1e-9 && k.residual <= TOL);
    assert!(finer.residual > TOL, "control did not fire");
    let (c, crep, _, ce) = descend(&SIZES, f64::INFINITY, f64::INFINITY, 0.3, &opts);
    println!("control, a check that always passes: {} points, error {ce:.2e}", c.size);
    assert!(crep.reached() && c.size == 33 && ce > 1e-4, "control did not fire");
    let (s, srep, _, _) = descend(&SIZES[..3], 1e-9, f64::INFINITY, 0.3, &opts);
    println!("control, no size above 65: {}", srep.end);
    let said = matches!(&srep.end, End::Stopped { p, why } if p.hi > 0.3 && why.contains("on 65 points"));
    assert!(!srep.reached() && s.size == 65 && said);
}

/// the bits of the last points and of the points taken from the k-th on
fn bits(hist: &[Point], taken: &[Taken]) -> Vec<u64> {
    let h = hist
        .iter()
        .flat_map(|pt| [pt.p.hi, pt.p.lo].into_iter().chain(pt.z.iter().flatten().copied()));
    let t = taken
        .iter()
        .flat_map(|t| [t.p.hi, t.p.lo, t.step, t.err, t.theta, t.next]);
    h.chain(t).map(f64::to_bits).collect()
}

/// The walk of the kernel to p = 0.45 with a target that lets the steps grow until the check refuses a prediction off by more than
/// 1e-3, resumed from what the hook saved. Pass, written before the first run: the unbroken walk has refused steps and changes of grid, and resumed at every
/// one of its points, from the saved history and next step in a new walker of the grid saved, the walk ends in the same
/// last points and takes the same steps, bit for bit; from the last point it takes none. The controls: resumed at the middle point with half the saved
/// step, and with the history less its first point, it does not.
#[test]
fn resumed_walk_repeats_the_unbroken_one() {
    let opts = WalkOpts {
        err_target: 1.0,
        ..Default::default()
    };
    let (k, rep, hist, _) = descend(&SIZES, 1e-9, 1e-3, 0.45, &opts);
    println!(
        "{} points, {} refused, last size {}",
        rep.taken.len(),
        rep.refused.len(),
        k.size
    );
    assert!(rep.reached() && !rep.refused.is_empty() && k.size == 97);
    let from = |i: usize, skip: usize, scale: f64| {
        let (h, next) = &k.saved[i];
        let mut h = h[skip..].to_vec();
        let mut w = Kernel::new(&SIZES, 1e-9);
        w.jump = 1e-3;
        w.set(h[0].z[0].len());
        let o = WalkOpts {
            step: next * scale,
            ..opts
        };
        let r = walk::<Double, _>(&mut w, &mut h, dd(0.45), &o).unwrap();
        bits(&h, &r.taken) == bits(&hist, &rep.taken[i + 1..])
    };
    assert!((0..rep.taken.len()).all(|i| from(i, 0, 1.0)));
    let mid = rep.taken.len() / 2;
    assert!(!from(mid, 0, 0.5) && !from(mid, 1, 1.0), "control did not fire");
}
