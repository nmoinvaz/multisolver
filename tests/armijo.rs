//! Armijo's rule (`Damping::Armijo`) and the hooks of `newton_with_hooks` (the caller's merit and the observer of
//! each step taken), on planted problems: F_i(z) = z_i^3 + z_i - c_i, increasing, so that |F|^2 has no minimum but
//! the root, whose first Newton step from 0 overshoots to z_i = c_i, and F_i(z) = z_i^2 + 1, which has no real root.
use multisolver::multidouble::linalg::ld_for;
use multisolver::newton::{
    exact, newton, newton_chord, newton_with_hooks, Damping, Factored, Hooks, NewtonOpts, StepEvent, Stop,
};
use multisolver::prec::{max_abs, parts};
use multisolver::{Double, Native, Precision, Problem, DD};

/// F_i(z) = z_i^3 + b z_i - c_i (cubic) or z_i^2 + c_i (square), decoupled, so that the Jacobian is diagonal
struct Planted {
    c: Vec<f64>,
    b: f64,
    cubic: bool,
}

fn scalars(z: &[&[f64]]) -> Vec<DD> {
    (0..z[0].len())
        .map(|i| <Double as Precision<Native>>::from_raw(&[z[0][i], z[1][i]]))
        .collect()
}

impl Problem<Double> for Planted {
    fn len(&self) -> usize {
        self.c.len()
    }
    fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<DD>, String> {
        let z = scalars(z);
        Ok(z.iter()
            .zip(&self.c)
            .map(|(&x, &c)| {
                if self.cubic {
                    x * x * x + DD::from_f64(self.b) * x - DD::from_f64(c)
                } else {
                    x * x + DD::from_f64(c)
                }
            })
            .collect())
    }
    fn jacobian(&self, z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        let z = scalars(z);
        let n = self.c.len();
        let ld = ld_for(n);
        let mut c = vec![vec![0.0; ld * n]; 2];
        for (i, &x) in z.iter().enumerate() {
            let d = if self.cubic {
                DD::from_f64(3.0) * x * x + DD::from_f64(self.b)
            } else {
                DD::from_f64(2.0) * x
            };
            c[0][i * ld + i] = d.hi;
            c[1][i * ld + i] = d.lo;
        }
        Ok((c, ld))
    }
}

fn cubic() -> Planted {
    Planted {
        c: vec![100.0, 50.0, 10.0],
        b: 1.0,
        cubic: true,
    }
}

fn zero(n: usize) -> Vec<Vec<f64>> {
    vec![vec![0.0; n]; 2]
}

/// an observer's record of a step: index, lambda, fnorm, fnorm_new and the iterate reached
type Seen = (usize, f64, f64, f64, Vec<Vec<f64>>);

/// z_i = 4, near the cubic problem's roots (4.57, 3.59 and 2)
fn near() -> Vec<Vec<f64>> {
    vec![vec![4.0; 3], vec![0.0; 3]]
}

/// the test's merit: the 2-norm of the hi parts, summed in order (not the library's scaled `norm2`)
fn merit(f: &[DD]) -> f64 {
    f.iter().map(|v| v.hi * v.hi).sum::<f64>().sqrt()
}

fn opts(damping: Damping) -> NewtonOpts {
    NewtonOpts {
        tol: 1e-28,
        max_iter: 40,
        damping,
        par: false,
        ..Default::default()
    }
}

fn bits(z: &[Vec<f64>]) -> Vec<u64> {
    z.iter().flatten().map(|v| v.to_bits()).collect()
}

/// Armijo's rule written out on its own: the step from the exact factors, the trials lambda = 1, 1/2, ... with the
/// test's merit and the fraction c, and a stop at max |F| <= tol or when no trial passes. It shares the problem, the
/// factors and the double-double arithmetic with the library, not the loop: (iterate, lambdas, why it stopped).
fn reference(pr: &Planted, c: f64, o: &NewtonOpts) -> (Vec<Vec<f64>>, Vec<f64>, &'static str) {
    let mut z = zero(pr.len());
    let mut lams = Vec::new();
    for _ in 0..o.max_iter {
        let f = Problem::<Double>::residual(pr, &parts(&z), false).unwrap();
        if max_abs::<Double>(&f) <= o.tol {
            return (z, lams, "tol");
        }
        let dz = exact::<Double, _>(pr, &parts(&z), false).unwrap().solve_neg(&f);
        let m0 = merit(&f);
        let mut lam = 1.0;
        let mut taken = None;
        for _ in 0..=o.max_halvings {
            let zt: Vec<DD> = (0..pr.len())
                .map(|i| <Double as Precision<Native>>::from_raw(&[z[0][i], z[1][i]]) + DD::from_f64(lam) * dz[i])
                .collect();
            let zt = vec![zt.iter().map(|v| v.hi).collect(), zt.iter().map(|v| v.lo).collect()];
            let ft = Problem::<Double>::residual(pr, &parts(&zt), false).unwrap();
            let mt = merit(&ft);
            if max_abs::<Double>(&ft).is_finite() && mt.is_finite() && mt <= (1.0 - c * lam) * m0 {
                taken = Some(zt);
                break;
            }
            lam *= 0.5;
        }
        match taken {
            Some(zt) => {
                z = zt;
                lams.push(lam);
            }
            None => return (z, lams, "no decrease"),
        }
    }
    (z, lams, "max iter")
}

/// Armijo's rule against its reference: pass, written before the first run, from z = 0 on the cubic problem with
/// fraction 1e-4 and the test's merit: the library converges (`Stop::Tol`, max |F| <= 1e-28) to the roots (every z_i
/// in [2, 5]), with at least one step shorter than lambda 1, and its iterate and lambdas are those of the
/// reference bit for bit. Control: the reference with fraction 0.5 takes other lambdas, which the comparison catches.
#[test]
fn armijo_matches_its_reference() {
    let pr = cubic();
    let o = opts(Damping::Armijo);
    let mut z = zero(3);
    let m: &dyn Fn(&[DD]) -> f64 = &merit;
    let hooks = Hooks {
        merit: Some(m),
        observe: None,
    };
    let rep = newton_with_hooks::<Double, _, _>(&pr, &mut z, &o, |z| exact::<Double, _>(&pr, z, false), hooks).unwrap();
    let (zr, lams, why) = reference(&pr, 1e-4, &o);
    println!("{:?}, {} steps, lambdas {:?}", rep.stop, rep.scale.len(), rep.scale);
    assert!(
        rep.converged && rep.stop == Stop::Tol && why == "tol",
        "{:?} / {why}",
        rep.stop
    );
    assert!(z[0].iter().all(|&x| (2.0..=5.0).contains(&x)), "{:?}", z[0]);
    assert!(rep.scale.iter().any(|&l| l < 1.0), "{:?}", rep.scale);
    assert!(bits(&z) == bits(&zr), "iterates differ from the reference");
    assert!(rep.scale == lams, "{:?} against {lams:?}", rep.scale);
    let (zc, lc, _) = reference(&pr, 0.5, &o);
    assert!(
        lc != rep.scale && bits(&zc) != bits(&z),
        "control: fraction 0.5 was not caught"
    );
}

/// No decrease: pass, written before the first run, on F_i = z_i^2 + 1 from z_i = 1e-3, whose Newton step of about
/// -500 overshoots at every lambda down to 2^-10: Armijo's rule stops at `Stop::NoDecrease` with z unchanged and no
/// step taken. Control: the residual rule from the same start takes its last halving, moving z.
#[test]
fn armijo_stops_without_decrease() {
    let pr = Planted {
        c: vec![1.0, 1.0],
        b: 0.0,
        cubic: false,
    };
    let start = vec![vec![1e-3; 2], vec![0.0; 2]];
    let mut z = start.clone();
    let rep = newton::<Double, _>(&pr, &mut z, &opts(Damping::Armijo)).unwrap();
    assert!(rep.stop == Stop::NoDecrease && !rep.converged, "{:?}", rep.stop);
    assert!(rep.scale.is_empty() && bits(&z) == bits(&start), "{:?}", rep.scale);
    let mut zr = start.clone();
    let rr = newton::<Double, _>(&pr, &mut zr, &opts(Damping::Residual)).unwrap();
    assert!(
        !rr.scale.is_empty() && bits(&zr) != bits(&start),
        "control: the residual rule took no step"
    );
}

/// The observer: pass, written before the first run. With each rule on the cubic problem from z = 4 (the correction
/// rule cannot take the overshoot from 0: its lambda falls below 2^-10 at once), an observer that always
/// goes on sees one event per step taken (indices 0, 1, ..., lambdas those of the report, each fnorm the last one's
/// fnorm_new and fnorm_new max |F| of the event's residual) and leaves the iterate bit for bit that of the run
/// without hooks. One that stops after the second step ends the run there (`Stop::Observer`, two steps, z the second
/// event's iterate). Control: a run stopped after one step differs from the full run's iterate.
#[test]
fn observer_sees_each_step() {
    let pr = cubic();
    for damping in [Damping::Armijo, Damping::Correction, Damping::Residual] {
        let o = opts(damping);
        let mut plain = near();
        let rp = newton::<Double, _>(&pr, &mut plain, &o).unwrap();
        let mut seen: Vec<Seen> = Vec::new();
        let mut obs = |ev: &StepEvent<Double>| {
            assert!(ev.fnorm_new == max_abs::<Double>(ev.f) && ev.fresh);
            seen.push((ev.it, ev.lam, ev.fnorm, ev.fnorm_new, ev.z.to_vec()));
            true
        };
        let hooks = Hooks {
            merit: None,
            observe: Some(&mut obs),
        };
        let mut z = near();
        let rep =
            newton_with_hooks::<Double, _, _>(&pr, &mut z, &o, |z| exact::<Double, _>(&pr, z, false), hooks).unwrap();
        assert!(
            bits(&z) == bits(&plain) && rep.scale == rp.scale,
            "{damping:?}: the observer changed the run"
        );
        assert!(
            seen.len() == rep.scale.len() && seen.len() >= 3,
            "{damping:?}: {} events",
            seen.len()
        );
        for (k, e) in seen.iter().enumerate() {
            assert!(e.0 == k && e.1 == rep.scale[k], "{damping:?}: event {k}");
            assert!(k == 0 || e.2 == seen[k - 1].3, "{damping:?}: event {k}'s fnorm");
        }
        let stop_after = |n: usize| {
            let mut obs = |ev: &StepEvent<Double>| ev.it + 1 < n;
            let hooks = Hooks {
                merit: None,
                observe: Some(&mut obs),
            };
            let mut z = near();
            let rep = newton_with_hooks::<Double, _, _>(&pr, &mut z, &o, |z| exact::<Double, _>(&pr, z, false), hooks)
                .unwrap();
            (rep, z)
        };
        let (r2, z2) = stop_after(2);
        assert!(
            r2.stop == Stop::Observer && r2.scale.len() == 2,
            "{damping:?}: {:?}",
            r2.stop
        );
        assert!(
            bits(&z2) == bits(&seen[1].4),
            "{damping:?}: not the second step's iterate"
        );
        let (_, z1) = stop_after(1);
        assert!(
            bits(&z1) != bits(&plain),
            "{damping:?}: control: one step reached the end"
        );
    }
}

/// A step retried with new factors counts once against max_iter: pass, written before the first run, on F(x) = x^3 -
/// 2x + 2 from x = 0 by the chord method (factors formed every second step) with Armijo's rule and max_iter 2. The
/// first step goes to x = 1 at lambda 1. The factors of x = 0 then give dz = 1/2, along which |F| rises at every
/// lambda, so the step is retried with the factors of x = 1 (dz = -1), and lambda 1/4 reaches x = 3/4: two steps,
/// lambdas [1, 1/4], x = 3/4 exactly, `Stop::MaxIter`. Control: max_iter 1 takes the first step alone.
#[test]
fn retry_with_new_factors_is_not_a_step() {
    let pr = Planted {
        c: vec![-2.0],
        b: -2.0,
        cubic: true,
    };
    let run = |max_iter: usize| {
        let o = NewtonOpts {
            max_iter,
            ..opts(Damping::Armijo)
        };
        let mut z = zero(1);
        let rep = newton_chord::<Double, _>(&pr, &mut z, &o, 2).unwrap();
        (rep, z)
    };
    let (rep, z) = run(2);
    assert!(
        rep.scale == [1.0, 0.25] && rep.stop == Stop::MaxIter,
        "{:?} {:?}",
        rep.scale,
        rep.stop
    );
    assert!(z[0][0] == 0.75 && z[1][0] == 0.0, "{:?}", z);
    let (r1, z1) = run(1);
    assert!(r1.scale == [1.0] && z1[0][0] == 1.0, "control: {:?} {:?}", r1.scale, z1);
}

/// The fraction must lie in [0, 1): pass, 1 and NaN are refused before any step, and 0 is taken.
#[test]
fn armijo_fraction_is_checked() {
    let pr = cubic();
    for (a, ok) in [(1.0, false), (f64::NAN, false), (0.0, true)] {
        let o = NewtonOpts {
            armijo: a,
            ..opts(Damping::Armijo)
        };
        let mut z = zero(3);
        let r = newton::<Double, _>(&pr, &mut z, &o);
        assert!(r.is_ok() == ok, "armijo {a}: {:?}", r.err());
    }
}
