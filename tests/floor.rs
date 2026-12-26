//! The floor rule and the precision ladder on planted problems whose roots are irrational: z_i = sqrt(a_i), a_i = 2 + i,
//! so that the residual in each precision has a floor at about its rounding. One problem is well conditioned (a
//! cyclic coupling); the other's Jacobian, the Hilbert matrix of order 22 times diag(2 z), has a condition of about
//! 10^31, past double-double factors' reach.
use multisolver::ladder::{jacobian_ladder, newton_ladder, residual_ladder, Prec, Solve, Stage};
use multisolver::multidouble::linalg::ld_for;
use multisolver::multidouble::od::OD;
use multisolver::newton::{newton, newton_with_source, Damping, Hooks, NewtonOpts, Scaling, Source, Stop};
use multisolver::prec::nan_max;
use multisolver::{Native, Precision, Problem, DD};
use std::cell::Cell;

/// F(z) = A u, u_i = z_i^2 - a_i, a_i = 2 + i, with A = I + k C (C the cyclic shift) or the Hilbert matrix
/// H_ij = 1 / (i + j + 1) rounded to double-double (`hilbert`), the same matrix in every precision. The root is
/// z*_i = sqrt(a_i) for any nonsingular A, and F's Jacobian is A diag(2 z). The rounded Hilbert matrix of order 22
/// has a condition of 2.72e31 (mpmath's singular values at 80 digits). Double-double factors of the Jacobian, its
/// entries rounded to 2^-106 independently, leave Newton's steps a linear contraction bounded by 2.7e31 2^-106, about
/// 0.3 (about 1e-5 per step in the runs here), and quad-double ones a contraction bounded by 2.7e31 2^-209.
struct Roots {
    n: usize,
    k: f64,
    hilbert: bool,
    residuals: Cell<usize>,
}

impl Roots {
    fn coupled() -> Self {
        Roots {
            n: 12,
            k: 0.3,
            hilbert: false,
            residuals: Cell::new(0),
        }
    }

    fn ill() -> Self {
        Roots {
            n: 22,
            k: 0.0,
            hilbert: true,
            residuals: Cell::new(0),
        }
    }

    /// A's entry (i, j) in P
    fn a<P: Precision<Native>>(&self, i: usize, j: usize) -> P::Scalar {
        if self.hilbert {
            P::from_dd(DD::ONE / DD::from_f64((i + j + 1) as f64))
        } else if i == j {
            P::ONE
        } else if j == (i + 1) % self.n {
            P::from_dd(DD::from_f64(self.k))
        } else {
            P::ZERO
        }
    }

    /// a start off the root by the factor 1 + rel in every unknown, in f64 (two parts, the second zero)
    fn start(&self, rel: f64) -> Vec<Vec<f64>> {
        let hi: Vec<f64> = (0..self.n).map(|i| (2.0 + i as f64).sqrt() * (1.0 + rel)).collect();
        vec![hi, vec![0.0; self.n]]
    }

    /// max |z_i - sqrt(a_i)|, in octo-double
    fn error(&self, z: &[Vec<f64>]) -> f64 {
        (0..self.n)
            .map(|i| {
                let mut p = [0.0; 8];
                for (q, part) in z.iter().enumerate() {
                    p[q] = part[i];
                }
                (OD::new(p) - OD::from_f64(2.0 + i as f64).sqrt()).to_f64().abs()
            })
            .fold(0.0, nan_max)
    }
}

fn scalars<P: Precision<Native>>(z: &[&[f64]]) -> Vec<P::Scalar> {
    (0..z[0].len())
        .map(|i| P::from_raw(&z.iter().map(|p| p[i]).collect::<Vec<_>>()))
        .collect()
}

impl<P: Precision<Native>> Problem<P> for Roots {
    fn len(&self) -> usize {
        self.n
    }
    fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<P::Scalar>, String> {
        self.residuals.set(self.residuals.get() + 1);
        let z = scalars::<P>(z);
        let u: Vec<P::Scalar> = (0..self.n)
            .map(|i| z[i] * z[i] - P::from_dd(DD::from_f64(2.0 + i as f64)))
            .collect();
        Ok((0..self.n)
            .map(|i| P::dot((0..self.n).map(|j| (self.a::<P>(i, j), u[j]))))
            .collect())
    }
    fn jacobian(&self, z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        let z = scalars::<P>(z);
        let two = P::from_dd(DD::from_f64(2.0));
        let ld = ld_for(self.n);
        let mut c = vec![vec![0.0; ld * self.n]; P::PARTS];
        for i in 0..self.n {
            for j in 0..self.n {
                let e = self.a::<P>(i, j) * (two * z[j]);
                for (q, cq) in c.iter_mut().enumerate() {
                    cq[j * ld + i] = P::part(e, q);
                }
            }
        }
        Ok((c, ld))
    }
}

fn opts(tol: f64, floor_cut: f64, damping: Damping) -> NewtonOpts {
    NewtonOpts {
        tol,
        floor_cut,
        damping,
        max_iter: 20,
        par: false,
        ..Default::default()
    }
}

/// Newton in double-double on the coupled problem from `rel` off the root, past its floor (tol 1e-60): (report,
/// residuals evaluated, max |z - z*|)
fn dd_run(rel: f64, o: &NewtonOpts) -> (multisolver::NewtonReport, usize, f64) {
    let pr = Roots::coupled();
    let mut z = pr.start(rel);
    let rep = newton::<multisolver::Double, _>(&pr, &mut z, o).unwrap();
    (rep, pr.residuals.get(), pr.error(&z))
}

/// The floor rule in double-double: pass, written before the first run, with any of the dampings (the trial's own
/// correction rule added with it) from 1e-3 off the root and tol 1e-60: the run stops at `Stop::Floor` within 8
/// steps, at max |F| <= 1e-29 with max |z - z*| <= 1e-30, and every step before the last cut max |F| by 10 or more.
#[test]
fn newton_stops_at_the_double_double_floor() {
    for damping in [Damping::Correction, Damping::Residual, Damping::Own] {
        let (rep, nres, err) = dd_run(1e-3, &opts(1e-60, 10.0, damping));
        let f = *rep.fnorm.last().unwrap();
        println!(
            "{damping:?}: {:?} after {} steps, {nres} residuals, max |F| {f:.3e}, max |z - z*| {err:.3e}",
            rep.stop,
            rep.scale.len()
        );
        assert!(matches!(rep.stop, Stop::Floor { .. }), "{:?}", rep.stop);
        assert!(rep.scale.len() <= 8 && f <= 1e-29 && err <= 1e-30, "{rep:?}");
        let steps = rep.scale.len();
        assert!(
            (1..steps).all(|i| rep.fnorm[i - 1] >= 10.0 * rep.fnorm[i]),
            "{:?}",
            rep.fnorm
        );
    }
}

/// The control of `newton_stops_at_the_double_double_floor`: with the rule off (floor_cut 0) the run must end
/// otherwise than at the floor and evaluate at least 5 residuals more, with any of the dampings.
#[test]
fn floor_control_rule_off_runs_on() {
    for damping in [Damping::Correction, Damping::Residual, Damping::Own] {
        let (on, n_on, _) = dd_run(1e-3, &opts(1e-60, 10.0, damping));
        let (off, n_off, _) = dd_run(1e-3, &opts(1e-60, 0.0, damping));
        println!(
            "{damping:?}: rule on {:?}, {n_on} residuals; off {:?}, {n_off} residuals",
            on.stop, off.stop
        );
        assert!(
            !matches!(off.stop, Stop::Floor { .. }) && n_off >= n_on + 5,
            "control did not fire: {:?} {n_off} {n_on}",
            off.stop
        );
    }
}

/// Newton's chord method (`newton_chord`, the factors of the start reused) on the coupled problem from 30% off the
/// root, past its floor (tol 1e-60), with the floor rule on: (report, max |z - z*|). With `through_with` the same
/// reused factors go through `newton_with`, which takes every factorization as formed at the step's iterate.
fn chord_run(through_with: bool) -> (multisolver::NewtonReport, f64) {
    let pr = Roots::coupled();
    let mut z = pr.start(0.3);
    let o = opts(1e-60, 10.0, Damping::Correction);
    let rep = if through_with {
        let f = multisolver::newton::reuse(1000, |z: &[&[f64]]| {
            multisolver::newton::exact::<multisolver::Double, _>(&pr, z, false)
        });
        multisolver::newton::newton_with::<multisolver::Double, _, _>(&pr, &mut z, &o, f).unwrap()
    } else {
        multisolver::newton::newton_chord::<multisolver::Double, _>(&pr, &mut z, &o, 1000).unwrap()
    };
    (rep, pr.error(&z))
}

/// Pass: the chord method's reused factors contract its steps only linearly (by about 0.3 here); with the floor rule
/// on, a reused factorization that gains too little is formed anew, so the run still ends at the floor, max |F| <=
/// 1e-29 and max |z - z*| <= 1e-30. The control: the same factors through `newton_with`, taken as fresh, must stop
/// the run early, above max |F| 1e-20.
#[test]
fn floor_rule_forms_reused_factors_again() {
    let (rep, err) = chord_run(false);
    let f = *rep.fnorm.last().unwrap();
    println!(
        "chord: {:?} after {} steps, max |F| {f:.3e}, max |z - z*| {err:.3e}",
        rep.stop,
        rep.scale.len()
    );
    assert!(
        matches!(rep.stop, Stop::Floor { .. }) && f <= 1e-29 && err <= 1e-30,
        "{rep:?}"
    );
    let (c, _) = chord_run(true);
    let fc = *c.fnorm.last().unwrap();
    println!(
        "control, reused factors through newton_with: {:?} at max |F| {fc:.3e}",
        c.stop
    );
    assert!(
        matches!(c.stop, Stop::Floor { .. }) && fc > 1e-20,
        "control did not fire: {c:?}"
    );
}

/// Pass: `newton_quasi` without updates applies the floor rule as `newton` does, stopping at `Stop::Floor` at max |F|
/// <= 1e-29 from 1e-3 off the root (tol 1e-60). The control: with the rule off it must end otherwise.
#[test]
fn quasi_newton_stops_at_the_floor() {
    let run = |floor_cut: f64| {
        let pr = Roots::coupled();
        let mut z = pr.start(1e-3);
        let q = multisolver::quasi::QuasiOpts {
            max_updates: 0,
            ..Default::default()
        };
        let f = |z: &[&[f64]]| multisolver::newton::exact::<multisolver::Double, _>(&pr, z, false);
        let o = opts(1e-60, floor_cut, Damping::Correction);
        multisolver::quasi::newton_quasi::<multisolver::Double, _, _>(&pr, &mut z, &o, &q, f)
            .unwrap()
            .0
    };
    let (on, off) = (run(10.0), run(0.0));
    println!(
        "quasi: rule on {:?} at {:.3e}; off {:?}",
        on.stop,
        on.fnorm.last().unwrap(),
        off.stop
    );
    assert!(matches!(on.stop, Stop::Floor { .. }) && *on.fnorm.last().unwrap() <= 1e-29);
    assert!(!matches!(off.stop, Stop::Floor { .. }), "control did not fire");
}

/// The floor rule waits for a small step: pass, from 10 times the root (steps that cut max |F| by about 4, with max
/// |dz| of order 1) the run still reaches the floor, max |F| <= 1e-29 and max |z - z*| <= 1e-30, with either damping.
#[test]
fn floor_rule_waits_for_a_small_step() {
    for damping in [Damping::Correction, Damping::Residual] {
        let (rep, _, err) = dd_run(9.0, &opts(1e-60, 10.0, damping));
        let f = *rep.fnorm.last().unwrap();
        println!(
            "{damping:?}: {:?} after {} steps, max |F| {f:.3e}, max |z - z*| {err:.3e}",
            rep.stop,
            rep.scale.len()
        );
        assert!(
            matches!(rep.stop, Stop::Floor { .. }) && f <= 1e-29 && err <= 1e-30,
            "{rep:?}"
        );
    }
}

/// The control of `floor_rule_waits_for_a_small_step`: without the bound on the step (floor_dz infinite) the rule
/// must stop the run at its first slow step, far from the root, max |F| above 1e-3.
#[test]
fn floor_control_without_the_step_bound_stops_early() {
    for damping in [Damping::Correction, Damping::Residual] {
        let o = NewtonOpts {
            floor_dz: f64::INFINITY,
            ..opts(1e-60, 10.0, damping)
        };
        let (rep, _, _) = dd_run(9.0, &o);
        let f = *rep.fnorm.last().unwrap();
        println!(
            "{damping:?}: {:?} after {} steps at max |F| {f:.3e}",
            rep.stop,
            rep.scale.len()
        );
        assert!(
            matches!(rep.stop, Stop::Floor { .. }) && f > 1e-3,
            "control did not fire: {rep:?}"
        );
    }
}

/// F(x, y) = (x - 1, y^2 - 10 H^2) in double-double: a linear equation of the larger residual and one whose unknown and
/// residual are tiny. From y = H the full step goes to 5.5 H, past the root sqrt(10) H, and y's simplified correction
/// is 2.25 of its step. `residuals` counts the evaluations.
struct Tiny {
    residuals: Cell<usize>,
}

const H: f64 = 1e-14;

impl Problem<multisolver::Double> for Tiny {
    fn len(&self) -> usize {
        2
    }
    fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<DD>, String> {
        self.residuals.set(self.residuals.get() + 1);
        let (x, y) = (DD::new(z[0][0], z[1][0]), DD::new(z[0][1], z[1][1]));
        Ok(vec![x - DD::ONE, y * y - DD::from_f64(10.0 * H * H)])
    }
    fn jacobian(&self, z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        let ld = ld_for(2);
        let mut c = vec![vec![0.0; 2 * ld]; 2];
        c[0][0] = 1.0;
        (c[0][ld + 1], c[1][ld + 1]) = (2.0 * z[0][1], 2.0 * z[1][1]);
        Ok((c, ld))
    }
}

/// `newton` and `newton_quasi` without updates on `Tiny` from (x, H) to max |F| 1e-50, with the floor rule on: each
/// one's report and residuals
fn tiny_runs(x: f64, scaling: Scaling) -> [(multisolver::NewtonReport, usize); 2] {
    let o = NewtonOpts {
        scaling,
        ..opts(1e-50, 10.0, Damping::Correction)
    };
    let q = multisolver::quasi::QuasiOpts {
        max_updates: 0,
        ..Default::default()
    };
    [false, true].map(|quasi| {
        let pr = Tiny {
            residuals: Cell::new(0),
        };
        let mut z = vec![vec![x, H], vec![0.0; 2]];
        let rep = if quasi {
            let f = |z: &[&[f64]]| multisolver::newton::exact::<multisolver::Double, _>(&pr, z, false);
            multisolver::quasi::newton_quasi::<multisolver::Double, _, _>(&pr, &mut z, &o, &q, f)
                .unwrap()
                .0
        } else {
            newton::<multisolver::Double, _>(&pr, &mut z, &o).unwrap()
        };
        println!(
            "x {x}, {scaling:?}, quasi {quasi}: {:?}, {} residuals, max |F| {:.3e}, lambda {:?}",
            rep.stop,
            pr.residuals.get(),
            rep.fnorm.last().unwrap(),
            rep.scale
        );
        (rep, pr.residuals.get())
    })
}

/// A refused full step that cuts max |F| by a lot is not at the floor. From x = 1 + 9e-13 the full step's max |dz| is
/// 9e-13, below `floor_dz`, and it cuts max |F| by more than 1e14. Pass: NLEQ-ERR's norm refuses it for y's sake, and
/// the run takes a shorter step and converges. The control: the 2-norm, in which x's step dominates, takes the full one.
#[test]
fn a_refused_step_of_large_cut_is_no_floor() {
    for (rep, _) in tiny_runs(1.0 + 9e-13, Scaling::Iterates { floor: 1e-16 }) {
        assert!(rep.converged && rep.scale[0] < 1.0, "{rep:?}");
    }
    for (rep, _) in tiny_runs(1.0 + 9e-13, Scaling::None) {
        assert!(rep.scale[0] == 1.0 && rep.fnorm[0] > 1e14 * rep.fnorm[1], "{rep:?}");
    }
}

/// A refused full step of small max |dz| that cuts max |F| by less than 10 is at the floor. From x = 1 the full step is
/// y's alone, and max |F| grows by 2.25. Pass: the run ends there at once, no step taken, after the two residuals of the
/// start and the full step.
#[test]
fn a_refused_step_of_small_cut_is_the_floor() {
    for (rep, residuals) in tiny_runs(1.0, Scaling::Iterates { floor: 1e-16 }) {
        assert!(
            matches!(rep.stop, Stop::Floor { cut, dz } if (0.44..0.45).contains(&cut) && dz < 1e-13),
            "{rep:?}"
        );
        assert!(rep.scale.is_empty() && residuals == 2);
    }
}

/// `newton_quasi` on the coupled problem from `rel` off the root (tol 1e-28), with `max_updates` updates at most per
/// factorization and the slow rule at `slow_steps`: (report, factorizations, state)
fn slow_run(rel: f64, max_updates: usize, slow_steps: usize) -> (multisolver::NewtonReport, usize, Vec<Vec<f64>>) {
    let pr = Roots::coupled();
    let mut z = pr.start(rel);
    let q = multisolver::quasi::QuasiOpts {
        max_updates,
        ..Default::default()
    };
    let o = NewtonOpts {
        slow_steps,
        max_iter: 60,
        ..opts(1e-28, 10.0, Damping::Correction)
    };
    let f = |z: &[&[f64]]| multisolver::newton::exact::<multisolver::Double, _>(&pr, z, false);
    let (rep, info) = multisolver::quasi::newton_quasi::<multisolver::Double, _, _>(&pr, &mut z, &o, &q, f).unwrap();
    (rep, info.factorizations, z)
}

/// The slow rule. From 1000 times the root each Newton step cuts max |F| by 4. Pass, written before the first run:
/// with the rule at 2 steps, `newton` and `newton_quasi` without updates stop at `Stop::Slow`, its cut in [3.9, 4.1],
/// after 2 steps, while the control without the rule converges after more than 10. From 10% off the root the rule
/// changes no bit of the run.
#[test]
fn slow_rule_stops_far_from_the_root_only() {
    let with = |slow_steps, rel| {
        let o = NewtonOpts {
            slow_steps,
            max_iter: 60,
            ..opts(1e-28, 10.0, Damping::Correction)
        };
        dd_run(rel, &o).0
    };
    for (rep, off) in [
        (with(2, 999.0), with(0, 999.0)),
        (slow_run(999.0, 0, 2).0, slow_run(999.0, 0, 0).0),
    ] {
        println!(
            "rule on {:?} after {} steps, off {:?} after {}",
            rep.stop,
            rep.scale.len(),
            off.stop,
            off.scale.len()
        );
        assert!(
            matches!(rep.stop, Stop::Slow { cut } if (3.9..4.1).contains(&cut)),
            "{rep:?}"
        );
        assert!(!rep.converged && rep.scale.len() == 2 && rep.fnorm.len() == 3);
        assert!(off.converged && off.scale.len() > 10, "{off:?}");
    }
    let (on, off) = (slow_run(0.1, 40, 2), slow_run(0.1, 40, 0));
    assert!(
        on.0.converged && on.0.fnorm == off.0.fnorm && on.2 == off.2,
        "{:?}",
        on.0
    );
}

/// Updates count toward the cut since the last new factors: from 1000 times the root with 2 updates at most per
/// factorization, a new factorization and its updates together cut max |F| by more than 10. Pass: the rule at 2 steps
/// changes no bit of the run, whose first four steps with new factors each cut by less than 10. The control is
/// `slow_rule_stops_far_from_the_root_only`, without updates.
#[test]
fn slow_rule_counts_the_updates_cut() {
    let (on, off) = (slow_run(999.0, 2, 2), slow_run(999.0, 2, 0));
    let cuts: Vec<f64> = on.0.fnorm.windows(2).map(|f| f[0] / f[1]).collect();
    println!("{:?}, {} factorizations, cuts {cuts:.1?}", on.0.stop, on.1);
    assert!(on.0.converged && on.1 >= 4, "{:?}", on.0);
    assert!((0..4).all(|i| cuts[3 * i] < 10.0));
    assert!(on.0.fnorm == off.0.fnorm && on.2 == off.2);
}

/// Steps with old factors count toward the cut too. From 1000 times the root every step cuts max |F| by 4, and the
/// source gives the Jacobian at each iterate but calls every second one old, so that two steps cut by 16. Pass, written
/// before the first run: the rule at 2 steps changes no bit of the run. The control is a source that calls every one
/// new, whose run stops at `Stop::Slow`.
#[test]
fn slow_rule_counts_the_cut_of_old_factors() {
    struct Labels<'a> {
        pr: &'a Roots,
        every: bool,
        old: bool,
    }
    impl Source<multisolver::Double, multisolver::newton::Exact<multisolver::Double>> for Labels<'_> {
        fn get(&mut self, z: &[&[f64]]) -> Result<(multisolver::newton::Exact<multisolver::Double>, bool), String> {
            let fresh = self.every || !self.old;
            self.old = fresh;
            multisolver::newton::exact::<multisolver::Double, _>(self.pr, z, false).map(|f| (f, fresh))
        }
        fn stale(&mut self) {
            self.old = false;
        }
    }
    let run = |slow_steps, every| {
        let pr = Roots::coupled();
        let mut z = pr.start(999.0);
        let o = NewtonOpts {
            slow_steps,
            max_iter: 60,
            ..opts(1e-28, 10.0, Damping::Correction)
        };
        let old = false;
        let mut src = Labels { pr: &pr, every, old };
        let rep = newton_with_source::<multisolver::Double, _, _>(&pr, &mut z, &o, &mut src, Hooks::default()).unwrap();
        (rep, z)
    };
    let (on, off, control) = (run(2, false), run(0, false), run(2, true));
    println!(
        "{:?} after {} steps; control {:?}",
        on.0.stop,
        on.0.scale.len(),
        control.0.stop
    );
    assert!(
        on.0.converged && on.0.fnorm == off.0.fnorm && on.1 == off.1,
        "{:?}",
        on.0
    );
    assert!(matches!(control.0.stop, Stop::Slow { .. }), "control did not fire");
}

/// One equation in double-double, given by its value and derivative
struct One(fn(DD) -> (DD, DD));

impl Problem<multisolver::Double> for One {
    fn len(&self) -> usize {
        1
    }
    fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<DD>, String> {
        Ok(vec![self.0(DD::new(z[0][0], z[1][0])).0])
    }
    fn jacobian(&self, z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        let d = self.0(DD::new(z[0][0], z[1][0])).1;
        let ld = ld_for(1);
        let col = |x: f64| (0..ld).map(|i| if i == 0 { x } else { 0.0 }).collect();
        Ok((vec![col(d.hi), col(d.lo)], ld))
    }
}

/// The first contraction of a damped step is its full step's, whichever side of the root the full step lands on. For
/// x^2 = 1 the full step contracts by 3/4 from 1/2, refused, and by 3/16 from 2; both runs take half of it, the first
/// by the damping and the second by `lambda0`. The control is the difference of the norms, (theta - (1 - lambda)) /
/// lambda^2 at least 0: right from 2, where the step's two terms have one sign, and 0 from 1/2, where they have not. A
/// full first step gives theta_0 itself, bit for bit, and a report without a step gives 0.
#[test]
fn first_contraction_is_the_full_steps() {
    let square = One(|x| (x * x - DD::ONE, x.mul_f(2.0)));
    let go = |x: f64, lambda0: f64| {
        let o = NewtonOpts {
            lambda0,
            ..opts(1e-28, 10.0, Damping::Correction)
        };
        let rep = newton::<multisolver::Double, _>(&square, &mut vec![vec![x], vec![0.0]], &o).unwrap();
        assert!(rep.converged && rep.theta_full.len() == rep.theta.len());
        let (lam, theta) = (rep.scale[0], rep.theta[0]);
        (
            lam,
            rep.first_contraction(),
            ((theta - (1.0 - lam)) / (lam * lam)).max(0.0),
        )
    };
    assert_eq!(go(0.5, 1.0), (0.5, 0.75, 0.0));
    assert_eq!(go(2.0, 0.5), (0.5, 0.1875, 0.1875));
    let (full, _, _) = dd_run(0.1, &opts(1e-28, 10.0, Damping::Correction));
    assert!(full.scale.iter().all(|&l| l == 1.0) && full.theta_full == full.theta);
    let (none, _, _) = dd_run(0.0, &opts(1.0, 10.0, Damping::Correction));
    assert!(none.scale.is_empty() && none.first_contraction() == 0.0);
}

/// Half a step of the linear x = 0 in a norm in which the step is 2^-1073: its full step ends on the root, a contraction
/// of 0, where lambda^2 times the step's norm is no double
#[test]
fn first_contraction_of_a_step_of_tiny_norm_is_a_number() {
    let line = One(|x| (x, DD::ONE));
    let o = NewtonOpts {
        lambda0: 0.5,
        max_iter: 1,
        scaling: Scaling::Iterates { floor: 2f64.powi(1023) },
        ..opts(0.0, 0.0, Damping::Correction)
    };
    let mut z = vec![vec![2f64.powi(-50)], vec![0.0]];
    let rep = newton::<multisolver::Double, _>(&line, &mut z, &o).unwrap();
    assert_eq!((rep.scale[0], rep.theta[0], rep.first_contraction()), (0.5, 0.5, 0.0));
}

/// The same with the new iterate's own correction. For x / sqrt(1 + x^2) = 0 from 1.1 the correction at the full step's
/// end is 1.52 of the step, so half is taken; it lands past the root, near it. To second order in the step the full
/// step's contraction reads 0.731, the difference of the norms 0.
#[test]
fn first_contraction_of_the_own_rule_is_the_full_steps() {
    let slope = One(|x| {
        let r = DD::ONE + x * x;
        (x / r.sqrt(), DD::ONE / (r * r.sqrt()))
    });
    let mut z = vec![vec![1.1], vec![0.0]];
    let rep = newton::<multisolver::Double, _>(&slope, &mut z, &opts(1e-28, 10.0, Damping::Own)).unwrap();
    assert!(rep.converged && rep.scale[0] == 0.5 && rep.theta[0] < 0.5, "{rep:?}");
    assert!(
        (rep.first_contraction() - 0.7309).abs() < 1e-4,
        "{}",
        rep.first_contraction()
    );
}

/// The slow rule with a damping that has none is an error, not a run without the rule
#[test]
fn slow_rule_needs_the_correction_rule() {
    for damping in [Damping::Residual, Damping::Armijo, Damping::Own] {
        let pr = Roots::coupled();
        let o = NewtonOpts {
            slow_steps: 2,
            ..opts(1e-28, 10.0, damping)
        };
        let e = newton::<multisolver::Double, _>(&pr, &mut pr.start(0.1), &o).unwrap_err();
        assert!(e.contains("slow_steps"), "{e}");
    }
}

/// the residuals' ladder (Jacobian formed and solved in double-double; 12 steps, then 6 chord steps per stage) on the
/// coupled problem from 1e-3 off the root, tol 1e-110, its first `stages` stages
fn residual_run(floor_cut: f64, stages: usize) -> (multisolver::ladder::LadderReport, f64) {
    let pr = Roots::coupled();
    let mut z = pr.start(1e-3);
    let mut st = residual_ladder(Prec::Double, Solve::Double, 12, 6);
    st.truncate(stages);
    let rep = newton_ladder(&pr, &mut z, &st, &opts(1e-110, floor_cut, Damping::Correction)).unwrap();
    (rep, pr.error(&z))
}

/// The residuals' ladder: pass, written before the first run: it converges to max |F| <= 1e-110 with max |z - z*| <=
/// 1e-110, its double-double and quad-double stages end at the floor and its octo-double stage at the tolerance, the
/// later two stages take at most 3 steps each, and at most 8 Jacobians are formed.
#[test]
fn residual_ladder_reaches_octo_double() {
    let (rep, err) = residual_run(10.0, 3);
    for (st, r) in &rep.stages {
        println!(
            "{:?}: {:?} after {} steps, max |F| {:.3e}",
            st.res,
            r.stop,
            r.scale.len(),
            r.fnorm.last().unwrap()
        );
    }
    println!("{} Jacobians, max |z - z*| {err:.3e}", rep.jacobians);
    assert!(rep.converged && err <= 1e-110, "{err:e}");
    let stops: Vec<Stop> = rep.stages.iter().map(|(_, r)| r.stop).collect();
    assert!(
        stops.len() == 3
            && matches!(stops[0], Stop::Floor { .. })
            && matches!(stops[1], Stop::Floor { .. })
            && stops[2] == Stop::Tol,
        "{stops:?}"
    );
    assert!(rep.stages[1..].iter().all(|(_, r)| r.scale.len() <= 3));
    assert!(rep.jacobians <= 8, "{}", rep.jacobians);
}

/// The controls of `residual_ladder_reaches_octo_double`: without its octo-double stage the ladder must end
/// unconverged at the quad-double floor, above 1e-100; and with the floor rule off its double-double stage must not
/// end at a floor.
#[test]
fn residual_ladder_controls() {
    let (short, _) = residual_run(10.0, 2);
    let (_, last) = short.stages.last().unwrap();
    let f = *last.fnorm.last().unwrap();
    println!("without octo-double: {:?} at {f:.3e}", last.stop);
    assert!(!short.converged && matches!(last.stop, Stop::Floor { .. }) && f > 1e-100);
    let (off, _) = residual_run(0.0, 3);
    println!("rule off: the double-double stage {:?}", off.stages[0].1.stop);
    assert!(!matches!(off.stages[0].1.stop, Stop::Floor { .. }));
}

/// the ladder `stages` on the ill-conditioned problem from 1e-3 off the root, tol 1e-100
fn ill_run(stages: &[Stage]) -> multisolver::ladder::LadderReport {
    let pr = Roots::ill();
    let mut z = pr.start(1e-3);
    newton_ladder(&pr, &mut z, stages, &opts(1e-100, 10.0, Damping::Correction)).unwrap()
}

/// The quad-double solve: pass, written before the first run: on the problem whose Jacobian has a condition of about
/// 2.7e31, the octo-double residual with the quad-double Jacobian solved in quad-double converges to max |F| <= 1e-100
/// within 8 steps.
#[test]
fn quad_double_solve_converges_on_an_ill_conditioned_jacobian() {
    let rep = ill_run(&[Stage::new(Prec::Octo, Prec::Quad, Solve::Quad, 8)]);
    let r = &rep.stages[0].1;
    println!(
        "qd solve: {:?} after {} steps, max |F| {:.3e}",
        r.stop,
        r.scale.len(),
        r.fnorm.last().unwrap()
    );
    assert!(rep.converged && r.scale.len() <= 8);
}

/// The control of `quad_double_solve_converges_on_an_ill_conditioned_jacobian`: the same Jacobian solved in
/// double-double, whose steps contract only linearly, must not converge within 8 steps.
#[test]
fn quad_double_solve_control_double_double_solve_stalls() {
    let rep = ill_run(&[Stage::new(Prec::Octo, Prec::Quad, Solve::Double, 8)]);
    let r = &rep.stages[0].1;
    println!(
        "dd solve: {:?} after {} steps, max |F| {:?}",
        r.stop,
        r.scale.len(),
        r.fnorm
    );
    assert!(!rep.converged, "control did not fire");
}

/// The Jacobians' ladder at the octo-double residual: pass, it converges, in its third stage (the quad-double solve),
/// the first two ending unconverged; the control: its first two stages alone must not converge.
#[test]
fn jacobian_ladder_hands_over_to_the_quad_double_solve() {
    let rep = ill_run(&jacobian_ladder(Prec::Octo, 8));
    for (st, r) in &rep.stages {
        println!(
            "{:?} J, {:?} solve: {:?} after {} steps, max |F| {:.3e}",
            st.jac,
            st.solve,
            r.stop,
            r.scale.len(),
            r.fnorm.last().unwrap()
        );
    }
    assert!(rep.converged && rep.stages.len() == 3 && rep.stages[2].0.solve == Solve::Quad);
    let short = ill_run(&jacobian_ladder(Prec::Octo, 8)[..2]);
    assert!(!short.converged, "control did not fire");
}
