//! `newton_with_source`: the caller's factors, and the retry with new ones of a step whose old ones gained too
//! little, on the planted problem F(z) = z^3 + z - 10 (root 2) from z = 4, where F = 58 and F' = 49.
use multisolver::multidouble::linalg::ld_for;
use multisolver::newton::{
    exact, newton, newton_with_source, Damping, Exact, Factored, Hooks, NewtonOpts, Source, StepEvent, Stop,
};
use multisolver::{Double, Native, Precision, Problem, DD};
use std::cell::Cell;

struct Cubic;

fn scalar(z: &[&[f64]]) -> DD {
    <Double as Precision<Native>>::from_raw(&[z[0][0], z[1][0]])
}

impl Problem<Double> for Cubic {
    fn len(&self) -> usize {
        1
    }
    fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<DD>, String> {
        let x = scalar(z);
        Ok(vec![x * x * x + x - DD::from_f64(10.0)])
    }
    fn jacobian(&self, z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        let x = scalar(z);
        let d = DD::from_f64(3.0) * x * x + DD::from_f64(1.0);
        let ld = ld_for(1);
        let mut c = vec![vec![0.0; ld]; 2];
        (c[0][0], c[1][0]) = (d.hi, d.lo);
        Ok((c, ld))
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

/// a constant slope as factors that are not fresh (or, `claims_fresh`, said to be), and the exact LU after `stale`
struct Src<'a> {
    slope: f64,
    claims_fresh: bool,
    pending: bool,
    gets: &'a Cell<usize>,
    stales: &'a Cell<usize>,
}

impl Source<Double, Fac> for Src<'_> {
    fn get(&mut self, z: &[&[f64]]) -> Result<(Fac, bool), String> {
        self.gets.set(self.gets.get() + 1);
        if std::mem::take(&mut self.pending) {
            return Ok((Fac::Exact(exact::<Double, _>(&Cubic, z, false)?), true));
        }
        Ok((Fac::Slope(self.slope), self.claims_fresh))
    }
    fn stale(&mut self) {
        self.stales.set(self.stales.get() + 1);
        self.pending = true;
    }
}

fn opts(max_iter: usize) -> NewtonOpts {
    NewtonOpts {
        tol: 1e-30,
        max_iter,
        damping: Damping::Armijo,
        par: false,
        ..Default::default()
    }
}

/// (report, z, gets, stales, the fresh flag of each step taken)
fn run(
    slope: f64,
    claims_fresh: bool,
    max_iter: usize,
) -> (multisolver::NewtonReport, Vec<Vec<f64>>, usize, usize, Vec<bool>) {
    let (gets, stales) = (Cell::new(0), Cell::new(0));
    let mut src = Src {
        slope,
        claims_fresh,
        pending: false,
        gets: &gets,
        stales: &stales,
    };
    let mut fresh = Vec::new();
    let mut obs = |ev: &StepEvent<Double>| {
        fresh.push(ev.fresh);
        true
    };
    let hooks = Hooks {
        merit: None,
        observe: Some(&mut obs),
    };
    let mut z = vec![vec![4.0], vec![0.0]];
    let rep = newton_with_source::<Double, _, _>(&Cubic, &mut z, &opts(max_iter), &mut src, hooks).unwrap();
    (rep, z, gets.get(), stales.get(), fresh)
}

/// Factors that point uphill: pass, written before the first run, from z = 4 with the slope -4 (dz = +14.5, along
/// which |F| rises at every lambda) and max_iter 3. Each step's old factors find no decrease, so the loop marks them
/// stale and takes the step again with the exact LU: three steps at lambda 1, all fresh, six gets and three stales,
/// and z bit for bit plain Newton's (`newton`) after three steps. Control: the same factors said to be fresh are not
/// retried, and the run stops at once with `Stop::NoDecrease`.
#[test]
fn old_factors_that_gain_nothing_are_retried_with_new_ones() {
    let (rep, z, gets, stales, fresh) = run(-4.0, false, 3);
    assert!(
        rep.scale == [1.0; 3] && rep.stop == Stop::MaxIter,
        "{:?} {:?}",
        rep.scale,
        rep.stop
    );
    assert!(
        gets == 6 && stales == 3 && fresh == [true; 3],
        "gets {gets} stales {stales} fresh {fresh:?}"
    );
    let mut zn = vec![vec![4.0], vec![0.0]];
    newton::<Double, _>(&Cubic, &mut zn, &opts(3)).unwrap();
    assert!(
        z[0][0].to_bits() == zn[0][0].to_bits() && z[1][0].to_bits() == zn[1][0].to_bits(),
        "{z:?} {zn:?}"
    );
    let (rc, _, gc, sc, fc) = run(-4.0, true, 3);
    assert!(
        rc.stop == Stop::NoDecrease && rc.scale.is_empty(),
        "control: {:?} {:?}",
        rc.stop,
        rc.scale
    );
    assert!(
        gc == 1 && sc == 0 && fc.is_empty(),
        "control: gets {gc} stales {sc} fresh {fc:?}"
    );
}

/// Factors good enough to descend: pass, written before the first run, from z = 4 with the slope 64 (dz = -58/64, F
/// falls from 58 to about 22.7) and max_iter 2: two steps at lambda 1 with the old factors (fresh false), two gets
/// and no stale.
#[test]
fn old_factors_that_descend_are_kept() {
    let (rep, _, gets, stales, fresh) = run(64.0, false, 2);
    assert!(
        rep.scale == [1.0; 2] && rep.stop == Stop::MaxIter,
        "{:?} {:?}",
        rep.scale,
        rep.stop
    );
    assert!(
        gets == 2 && stales == 0 && fresh == [false; 2],
        "gets {gets} stales {stales} fresh {fresh:?}"
    );
}
