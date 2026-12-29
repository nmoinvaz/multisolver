//! The correction's stop `tol_dz` on solves that end short of their tolerance (`Factored::last_converged`): on
//! F(x) = x^2 - 2 with factors whose solves from the `from`-th on are 1e-12 of the correction, small enough for `tol_dz`
//! while max |F| is large, in every loop that has the stop and through every wrapper of factors.
use multisolver::deflation::{DeflationOpts, Without};
use multisolver::gcr::{newton_refined, GcrOpts};
use multisolver::ladder::{newton_ladder_with, LadderHooks, Prec, Solve, Stage};
use multisolver::multidouble::linalg::ld_for;
use multisolver::newton::{newton_with, reuse, Damping, Factored, Stop};
use multisolver::quasi::{newton_quasi, QuasiOpts};
use multisolver::subspace::Deflated;
use multisolver::{Double, Jvp, Native, NewtonOpts, NewtonReport, Octo, Precision, Problem, Quad, DD};
use std::cell::Cell;
use std::rc::Rc;

/// x^2 - 2
struct Square;

fn scalar<P: Precision<Native>>(z: &[&[f64]]) -> P::Scalar {
    P::new(&z.iter().map(|p| p[0]).collect::<Vec<_>>())
}

fn of<P: Precision<Native>>(x: f64) -> P::Scalar {
    P::from_dd(DD::from_f64(x))
}

impl<P: Precision<Native>> Problem<P> for Square {
    fn len(&self) -> usize {
        1
    }
    fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<P::Scalar>, String> {
        let x = scalar::<P>(z);
        Ok(vec![x * x - of::<P>(2.0)])
    }
    fn jacobian(&self, z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        let ld = ld_for(1);
        let mut c = vec![vec![0.0; ld]; P::PARTS];
        c.iter_mut().zip(z).for_each(|(c, p)| c[0] = 2.0 * p[0]);
        Ok((c, ld))
    }
}

impl<P: Precision<Native>> Jvp<P> for Square {
    fn jvp(&self, z: &[&[f64]], v: &[&[f64]], _par: bool) -> Result<Vec<P::Scalar>, String> {
        Ok(vec![scalar::<P>(z) * scalar::<P>(v) * of::<P>(2.0)])
    }
}

/// 1 / (2 x) in f64 with the run's count of solves; those from the `from`-th on give 1e-12 of the correction, and say so
/// unless `hides`
#[derive(Clone)]
struct Short {
    inv: f64,
    solves: Rc<Cell<usize>>,
    from: usize,
    hides: bool,
}

impl Short {
    fn is(&self) -> bool {
        self.solves.get() >= self.from
    }
}

impl<P: Precision<Native>> Factored<P> for Short {
    fn solve_neg(&self, r: &[P::Scalar]) -> Vec<P::Scalar> {
        self.solves.set(self.solves.get() + 1);
        let c = of::<P>(if self.is() { -1e-12 * self.inv } else { -self.inv });
        r.iter().map(|&v| v * c).collect()
    }
    fn last_converged(&self) -> bool {
        self.hides || !self.is()
    }
}

fn opts(damping: Damping) -> NewtonOpts {
    NewtonOpts {
        tol: 1e-28,
        tol_dz: 1e-6,
        damping,
        par: false,
        ..Default::default()
    }
}

/// every loop with the stop and every wrapper of factors, from x = 3 with solves short from the `from`-th on
fn every(from: usize, hides: bool) -> Vec<(&'static str, NewtonReport)> {
    let form = || {
        let solves = Rc::new(Cell::new(0));
        move |z: &[&[f64]]| {
            Ok(Short {
                inv: 0.5 / z[0][0],
                solves: solves.clone(),
                from,
                hides,
            })
        }
    };
    let start = || vec![vec![3.0], vec![0.0]];
    let (own, correction) = (opts(Damping::Own), opts(Damping::Correction));
    let with = |o: &NewtonOpts| newton_with::<Double, _, _>(&Square, &mut start(), o, form()).unwrap();
    let mut out = vec![("own", with(&own)), ("correction", with(&correction))];
    let f = form();
    let r = newton_quasi::<Double, _, _>(&Square, &mut start(), &correction, &QuasiOpts::default(), f);
    out.push(("quasi", r.unwrap().0));
    let r = newton_with::<Double, _, _>(&Square, &mut start(), &correction, reuse(1, form()));
    out.push(("reuse", r.unwrap()));
    let f = form();
    let r = newton_with::<Double, _, _>(&Square, &mut start(), &correction, |z| {
        Ok(Deflated {
            inner: f(z)?,
            basis: vec![],
        })
    });
    out.push(("deflated", r.unwrap()));
    let f = form();
    let without = Without::<Double, _>::new(&Square, &[], DeflationOpts::default()).unwrap();
    let r = newton_with::<Double, _, _>(&without, &mut start(), &correction, |z| {
        without.factors(z, f(z)?, false)
    });
    out.push(("without", r.unwrap()));
    let f = form();
    let mut given = move |_: usize, z: &[&[f64]]| f(z).map(|f| Some((f, true)));
    let hooks = LadderHooks {
        factors: Some(&mut given),
        observe: None,
    };
    let stage = Stage::new(Prec::Double, Prec::Double, Solve::Double, 20);
    let r = newton_ladder_with(&Square, &mut start(), &[stage], &correction, hooks);
    out.push(("ladder", r.unwrap().stages.remove(0).1));
    out
}

/// Pass, written before the first run: with solves short from the second on (the first step's simplified correction, or
/// the first trial's own) no loop converges, whichever wrapper the factors are in, nor does the quasi-Newton loop with
/// solves short from the third on (its first update). Controls: with factors that hide it each run ends converged by
/// `Stop::TolDz` at max |F| above 0.1, and with no short solve each ends converged with max |F| at most 3e-6, the slope
/// 2 sqrt 2 times `tol_dz`.
#[test]
fn a_short_solve_does_not_end_a_loop() {
    for from in [2, 3] {
        let updates = |v: Vec<(&'static str, NewtonReport)>| v.into_iter().filter(move |r| from == 2 || r.0 == "quasi");
        for (name, r) in updates(every(from, true)) {
            println!(
                "{name}, short from {from}, hidden: {:?}, max |F| {:.1e}",
                r.stop,
                r.fnorm.last().unwrap()
            );
            assert!(
                r.converged && r.stop == Stop::TolDz && *r.fnorm.last().unwrap() > 0.1,
                "control: {name}"
            );
        }
        for (name, r) in updates(every(from, false)) {
            println!(
                "{name}, short from {from}: {:?}, max |F| {:.1e}",
                r.stop,
                r.fnorm.last().unwrap()
            );
            assert!(
                !r.converged,
                "{name}: converged at max |F| {:e}",
                r.fnorm.last().unwrap()
            );
        }
    }
    for (name, r) in every(usize::MAX, false) {
        let last = *r.fnorm.last().unwrap();
        println!("{name}, none short: {:?}, max |F| {last:.1e}", r.stop);
        assert!(r.converged && last <= 3e-6, "{name}: {:?} at max |F| {last:e}", r.stop);
    }
}

/// Pass, written before the first run: a solve that forms the deflated matrix of `Without` short makes every later
/// solve through it short. Control: with that solve whole they are not.
#[test]
fn a_short_solve_behind_the_deflation_is_told() {
    let root = vec![vec![-(2f64.sqrt())], vec![0.0]];
    let without = Without::<Double, _>::new(&Square, &[root], DeflationOpts::default()).unwrap();
    let short_at = |k: usize| {
        let solves = Rc::new(Cell::new(0));
        let lu = OneShort { k, solves };
        let f = without.factors(&[&[3.0], &[0.0]], lu, false).unwrap();
        f.solve_neg(&[DD::ONE]);
        f.last_converged()
    };
    assert!(!short_at(1) && !short_at(2));
    assert!(short_at(3), "control");
}

/// the k-th solve alone is short
struct OneShort {
    k: usize,
    solves: Rc<Cell<usize>>,
}

impl Factored<Double> for OneShort {
    fn solve_neg(&self, r: &[DD]) -> Vec<DD> {
        self.solves.set(self.solves.get() + 1);
        r.iter().map(|&v| -v.mul_f(1.0 / 6.0)).collect()
    }
    fn last_converged(&self) -> bool {
        self.solves.get() != self.k
    }
}

/// the identity
struct One;

impl<P: Precision<Native>> Factored<P> for One {
    fn solve_neg(&self, r: &[P::Scalar]) -> Vec<P::Scalar> {
        r.iter().map(|&v| -v).collect()
    }
}

/// Pass, written before the first run: from x = 0, where the Jacobian is zero, every solve of `newton_refined` ends
/// unconverged at the correction 0, and no run converges, in any precision. Control: from x = 1 each converges.
#[test]
fn a_refined_solve_that_fails_does_not_end_the_loop() {
    fn run<P: Precision<Native>>(x: f64) -> NewtonReport {
        let mut z = vec![vec![0.0]; P::PARTS];
        z[0][0] = x;
        let o = opts(Damping::Own);
        newton_refined::<P, _, _>(&Square, &mut z, &o, &GcrOpts::default(), |_| Ok(One))
            .unwrap()
            .0
    }
    for f in [run::<Double>, run::<Quad>, run::<Octo>] {
        let r = f(0.0);
        assert!(!r.converged, "{:?} at max |F| {:?}", r.stop, r.fnorm);
        assert!(f(1.0).converged, "control");
    }
}
