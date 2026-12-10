//! The trial's own correction rule (`Damping::Own`) on planted problems: F(x) = x^2 - 1 (root 1) from x = 1/8, where
//! the full Newton step lands at 4.0625 with max |F| 15.5 against 0.98 at the start, so that the residual, Armijo
//! and correction rules all refuse it while the trial's own correction (1.91) is smaller than the step (3.94). Its
//! floor rule is tested with the others' in tests/floor.rs.
use multisolver::multidouble::linalg::ld_for;
use multisolver::newton::{
    exact, newton, newton_with_source, Damping, Exact, Factored, Hooks, NewtonOpts, NewtonReport, Source, StepEvent,
    Stop,
};
use multisolver::{Double, Native, Precision, Problem, DD};
use std::cell::Cell;

/// x^2 - c
struct Square(f64);

fn scalar(z: &[&[f64]]) -> DD {
    <Double as Precision<Native>>::from_raw(&[z[0][0], z[1][0]])
}

impl Problem<Double> for Square {
    fn len(&self) -> usize {
        1
    }
    fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<DD>, String> {
        let x = scalar(z);
        Ok(vec![x * x - DD::from_f64(self.0)])
    }
    fn jacobian(&self, z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        let d = scalar(z) * DD::from_f64(2.0);
        let ld = ld_for(1);
        let mut c = vec![vec![0.0; ld]; 2];
        (c[0][0], c[1][0]) = (d.hi, d.lo);
        Ok((c, ld))
    }
}

fn opts(damping: Damping, tol: f64, floor_cut: f64) -> NewtonOpts {
    NewtonOpts {
        tol,
        max_iter: 30,
        max_halvings: 10,
        damping,
        floor_cut,
        par: false,
        ..NewtonOpts::default()
    }
}

/// a constant slope s (dz = -r / s, s a power of two so that the division is exact) or the exact LU
enum Fac {
    Slope(f64),
    Exact(Exact<Double>),
}

impl Factored<Double> for Fac {
    fn solve_neg(&self, r: &[DD]) -> Vec<DD> {
        match self {
            Fac::Slope(s) => r.iter().map(|&v| -v * DD::from_f64(1.0 / s)).collect(),
            Fac::Exact(e) => e.solve_neg(r),
        }
    }
}

/// the exact factors at every point asked, or (`old`) the start's slope 1/4 at every point, said to be fresh: the
/// control, whose trials are judged by the start's factors
struct Src {
    old: bool,
}

impl Source<Double, Fac> for Src {
    fn get(&mut self, z: &[&[f64]]) -> Result<(Fac, bool), String> {
        if self.old {
            return Ok((Fac::Slope(0.25), true));
        }
        Ok((Fac::Exact(exact::<Double, _>(&Square(1.0), z, false)?), true))
    }
    fn stale(&mut self) {}
}

/// the run from x = 1/8 with `src` and the observer's count of steps
fn from_eighth(old: bool) -> (NewtonReport, f64, usize) {
    let mut z = vec![vec![0.125], vec![0.0]];
    let seen = Cell::new(0usize);
    let mut obs = |_: &StepEvent<Double>| {
        seen.set(seen.get() + 1);
        true
    };
    let hooks = Hooks {
        merit: None,
        observe: Some(&mut obs),
    };
    let rep = newton_with_source::<Double, _, _>(
        &Square(1.0),
        &mut z,
        &opts(Damping::Own, 1e-30, 0.0),
        &mut Src { old },
        hooks,
    )
    .unwrap();
    (rep, scalar(&[&z[0], &z[1]]).hi - 1.0, seen.get())
}

/// Pass, written before the first run: from x = 1/8 the trial's own correction rule takes the full step every time
/// (each lambda 1), and its own corrections fall, to x = 1 within 1e-30 (stop Tol) in at most 12 steps, the observer
/// called once per step; the residual, Armijo and correction rules each halve the first step (lambda below 1). The
/// control: the trials judged with the start's factors (slope 1/4) instead of their own refuse the full step (62
/// against 3.94) and the first lambda is 1/4.
#[test]
fn own_correction_takes_the_full_steps_the_others_refuse() {
    let (rep, err, seen) = from_eighth(false);
    println!(
        "own: stop {:?}, lambdas {:?}, own corrections {:?}, x - 1 = {err:.3e}, observed {seen}",
        rep.stop, rep.scale, rep.dz_bar
    );
    assert_eq!(rep.stop, Stop::Tol);
    assert!(rep.converged && err.abs() <= 1e-30, "x - 1 = {err:e}");
    assert!(
        rep.scale.iter().all(|&l| l == 1.0) && rep.scale.len() <= 12,
        "{:?}",
        rep.scale
    );
    assert!(rep.dz_bar.windows(2).all(|w| w[1] < w[0]), "{:?}", rep.dz_bar);
    assert_eq!(seen, rep.scale.len());
    for damping in [Damping::Residual, Damping::Armijo, Damping::Correction] {
        let mut z = vec![vec![0.125], vec![0.0]];
        let r = newton::<Double, _>(&Square(1.0), &mut z, &opts(damping, 1e-30, 0.0)).unwrap();
        println!("{damping:?}: first lambda {:?}, stop {:?}", r.scale.first(), r.stop);
        assert!(
            r.scale.first().is_some_and(|&l| l < 1.0),
            "{damping:?} took the full step"
        );
    }
    let (ctl, _, _) = from_eighth(true);
    println!("control: lambdas {:?}", ctl.scale);
    assert_eq!(ctl.scale.first(), Some(&0.25), "control did not fire as written");
}
