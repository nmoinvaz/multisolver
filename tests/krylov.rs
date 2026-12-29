//! The Newton-Krylov method on a kept preconditioner (`krylov::newton_krylov`) on a planted nonlinear system: a cubic
//! term on a tridiagonal matrix, F_i = 4 z_i + z_i^3 - z_(i-1) - z_(i+1) - b_i, with a dyadic root z* and b formed
//! exactly from it. The preconditioner is the f64 LU of the Jacobian where it was formed.
use multisolver::gcr::GcrOpts;
use multisolver::krylov::{newton_krylov, Kept, KrylovOpts};
use multisolver::multidouble::linalg::ld_for;
use multisolver::newton::{Damping, Factored, FactorsIn};
use multisolver::prec::nan_max;
use multisolver::{Double, Jvp, Native, NewtonOpts, NewtonReport, Octo, Precision, Problem, Quad, DD};

const N: usize = 24;

struct Cubic<P: Precision<Native>> {
    b: Vec<P::Scalar>,
    /// the relative error of the products' diagonal (a control)
    off: f64,
}

fn root(i: usize) -> f64 {
    0.5 + (i * 5 % 16) as f64 / 8.0
}

fn state<P: Precision<Native>>(z: &[&[f64]]) -> Vec<P::Scalar> {
    (0..N)
        .map(|i| P::new(&z.iter().map(|p| p[i]).collect::<Vec<_>>()))
        .collect()
}

/// 4 x_i - x_(i-1) - x_(i+1)
fn linear<P: Precision<Native>>(x: &[P::Scalar], i: usize) -> P::Scalar {
    let mut t = x[i] * P::from_dd(DD::from_f64(4.0));
    if i > 0 {
        t = t - x[i - 1];
    }
    if i + 1 < N {
        t = t - x[i + 1];
    }
    t
}

impl<P: Precision<Native>> Cubic<P> {
    /// the system with the root z* + shift in every unknown
    fn new(shift: f64) -> Self {
        let xs: Vec<P::Scalar> = (0..N).map(|i| P::from_dd(DD::from_f64(root(i) + shift))).collect();
        let b = (0..N).map(|i| linear::<P>(&xs, i) + xs[i] * xs[i] * xs[i]).collect();
        Cubic { b, off: 0.0 }
    }
    fn slope(x: P::Scalar) -> P::Scalar {
        x * x * P::from_dd(DD::from_f64(3.0))
    }
}

impl<P: Precision<Native>> Problem<P> for Cubic<P> {
    fn len(&self) -> usize {
        N
    }
    fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<P::Scalar>, String> {
        let x = state::<P>(z);
        Ok((0..N)
            .map(|i| linear::<P>(&x, i) + x[i] * x[i] * x[i] - self.b[i])
            .collect())
    }
    fn jacobian(&self, _z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        Err("a Newton-Krylov run takes no Jacobian".to_string())
    }
}

impl<P: Precision<Native>> Jvp<P> for Cubic<P> {
    fn jvp(&self, z: &[&[f64]], v: &[&[f64]], _par: bool) -> Result<Vec<P::Scalar>, String> {
        let (x, v) = (state::<P>(z), state::<P>(v));
        let off = P::from_dd(DD::from_f64(1.0 + self.off));
        Ok((0..N)
            .map(|i| linear::<P>(&v, i) + Self::slope(x[i]) * v[i] * off)
            .collect())
    }
}

/// the Jacobian at z rounded to f64, factored in double-double
fn form(z: &[&[f64]]) -> Result<FactorsIn<Double>, String> {
    let ld = ld_for(N);
    let mut c = vec![vec![0.0; ld * N]; 2];
    for j in 0..N {
        c[0][j * ld + j] = 4.0 + 3.0 * z[0][j] * z[0][j];
        if j > 0 {
            c[0][j * ld + j - 1] = -1.0;
            c[0][(j - 1) * ld + j] = -1.0;
        }
    }
    Ok(FactorsIn(<Double as Precision<Native>>::lu_factor(N, ld, c, false)?))
}

/// z* + shift with each unknown moved by d in turn up and down
fn start<P: Precision<Native>>(shift: f64, d: f64) -> Vec<Vec<f64>> {
    let mut z = vec![vec![0.0; N]; P::PARTS];
    for (i, v) in z[0].iter_mut().enumerate() {
        *v = root(i) + shift + if i % 2 == 0 { d } else { -d };
    }
    z
}

/// the largest error of z against z* + shift
fn error<P: Precision<Native>>(z: &[Vec<f64>], shift: f64) -> f64 {
    let z: Vec<&[f64]> = z.iter().map(|p| &p[..]).collect();
    let miss = |(i, &x): (usize, &P::Scalar)| P::to_dd(x - P::from_dd(DD::from_f64(root(i) + shift))).hi.abs();
    state::<P>(&z).iter().enumerate().map(miss).fold(0.0, nan_max)
}

fn opts(tol: f64) -> NewtonOpts {
    NewtonOpts {
        tol,
        damping: Damping::Residual,
        max_iter: 12,
        ..Default::default()
    }
}

type Pc = FactorsIn<Double>;

fn run<P: Precision<Native>, K: Precision<Native>>(
    pr: &Cubic<P>,
    z: &mut Vec<Vec<f64>>,
    o: &NewtonOpts,
    kept: &mut Kept<Pc>,
) -> NewtonReport {
    newton_krylov::<P, K, _, _>(pr, z, o, &KrylovOpts::default(), kept, form).unwrap()
}

/// Pass, written before the first run: from z* moved by 0.01, with one preconditioner formed at the start, the run
/// converges to 1e-28, 1e-60 and 1e-120 in double-, quad- and octo-double, no solve ending unconverged, and with the
/// Krylov vectors in double-double for quad-double and in quad-double for octo-double as well, under both damping
/// rules. Control: with the products' diagonal off by 1 percent no run converges in the same number of steps.
#[test]
fn one_preconditioner_serves_a_run() {
    fn check<P: Precision<Native>, K: Precision<Native>>(name: &str, tol: f64) {
        for damping in [Damping::Residual, Damping::Correction] {
            let mut pr = Cubic::<P>::new(0.0);
            let (mut z, mut kept) = (start::<P>(0.0, 0.01), Kept::new());
            let o = NewtonOpts { damping, ..opts(tol) };
            let rep = run::<P, K>(&pr, &mut z, &o, &mut kept);
            let (steps, e) = (rep.scale.len(), error::<P>(&z, 0.0));
            println!(
                "{name}, {damping:?}: {steps} steps, {} solves, {} products, error {e:.1e}",
                kept.solves, kept.products
            );
            assert!(rep.converged && e <= tol, "{name}: {:?}, error {e:e}", rep.stop);
            assert_eq!((kept.formed, kept.unconverged), (1, 0), "{name}");
            pr.off = 0.01;
            let o = NewtonOpts { max_iter: steps, ..o };
            let rep = run::<P, K>(&pr, &mut start::<P>(0.0, 0.01), &o, &mut Kept::new());
            assert!(!rep.converged, "{name}: control, wrong products converged as fast");
        }
    }
    check::<Double, Double>("double", 1e-28);
    check::<Quad, Quad>("quad", 1e-60);
    check::<Quad, Double>("quad, Krylov vectors in double", 1e-60);
    check::<Octo, Octo>("octo", 1e-120);
    check::<Octo, Quad>("octo, Krylov vectors in quad", 1e-120);
}

/// Pass, written before the first run: from z* moved by 2, where the Jacobian's diagonal changes by up to 10 times on
/// the way, with at most 8 products a solve, the run forms more than one preconditioner and fewer than one per step,
/// ends no solve unconverged and reaches z* to 1e-28. Control: given the start's preconditioner whenever it asks for a
/// new one, solves end unconverged.
#[test]
fn a_worn_preconditioner_is_formed_again() {
    let pr = Cubic::<Double>::new(0.0);
    let k = KrylovOpts {
        gcr: GcrOpts {
            max_products: 8,
            ..KrylovOpts::default().gcr
        },
        ..Default::default()
    };
    let z0 = start::<Double>(0.0, 2.0);
    let (mut z, mut kept) = (z0.clone(), Kept::new());
    let rep = newton_krylov::<Double, Double, _, _>(&pr, &mut z, &opts(1e-28), &k, &mut kept, form).unwrap();
    let (steps, e) = (rep.scale.len(), error::<Double>(&z, 0.0));
    println!(
        "{steps} steps, {} preconditioners, {} products, error {e:.1e}",
        kept.formed, kept.products
    );
    assert!(rep.converged && e <= 1e-28 && kept.unconverged == 0, "{rep:?}");
    assert!(
        kept.formed > 1 && kept.formed < steps,
        "{} in {steps} steps",
        kept.formed
    );
    let (mut z, mut stuck) = (z0.clone(), Kept::new());
    let at_start = |_: &[&[f64]]| form(&[&z0[0], &z0[1]]);
    newton_krylov::<Double, Double, _, _>(&pr, &mut z, &opts(1e-28), &k, &mut stuck, at_start).unwrap();
    println!(
        "control, never renewed: {} of {} solves unconverged",
        stuck.unconverged, stuck.solves
    );
    assert!(stuck.unconverged > 0, "control did not fire");
}

/// Pass, written before the first run: a second run, to the root moved by 1/64, takes the first one's preconditioner
/// and forms none, and reaches its root to 1e-60. Control: without it the second run forms one.
#[test]
fn a_preconditioner_is_kept_between_runs() {
    let mut kept = Kept::new();
    let mut z = start::<Quad>(0.0, 0.01);
    assert!(run::<Quad, Quad>(&Cubic::new(0.0), &mut z, &opts(1e-60), &mut kept).converged);
    let (mut again, next) = (z.clone(), Cubic::<Quad>::new(1.0 / 64.0));
    let rep = run::<Quad, Quad>(&next, &mut z, &opts(1e-60), &mut kept);
    assert!(rep.converged && error::<Quad>(&z, 1.0 / 64.0) <= 1e-60);
    assert_eq!(kept.formed, 1);
    let mut fresh = Kept::new();
    run::<Quad, Quad>(&next, &mut again, &opts(1e-60), &mut fresh);
    assert_eq!(fresh.formed, 1, "control: a run without a preconditioner formed none");
}

/// Pass, written before the first run: with the residual alone ending the solves (step_tol 1), solves to eta reach the
/// root to 1e-100 in octo-double in at most one step more and fewer products than solves all as close as `eta_min`.
/// Control: with eta held at 0.1 the run takes more steps than that.
#[test]
fn solves_go_as_far_as_the_step_needs() {
    let with = |eta_min: f64, eta_max: f64| {
        let k = KrylovOpts {
            gcr: GcrOpts {
                step_tol: 1.0,
                ..Default::default()
            },
            eta_min,
            eta_max,
        };
        let (mut z, mut kept) = (start::<Octo>(0.0, 0.01), Kept::new());
        let o = NewtonOpts {
            max_iter: 200,
            ..opts(1e-100)
        };
        let rep = newton_krylov::<Octo, Octo, _, _>(&Cubic::new(0.0), &mut z, &o, &k, &mut kept, form).unwrap();
        assert!(rep.converged && error::<Octo>(&z, 0.0) <= 1e-100);
        (rep.scale.len(), kept.products)
    };
    let (eta, close, loose) = (with(1e-60, 1e-3), with(1e-60, 1e-60), with(0.1, 0.1));
    println!("(steps, products): to eta {eta:?}, all to 1e-60 {close:?}, all to 0.1 {loose:?}");
    assert!(eta.0 <= close.0 + 1 && eta.1 < close.1);
    assert!(loose.0 > close.0 + 1, "control did not fire");
}

/// A Krylov precision wider than the state's, and eta out of order, are refused before any work
#[test]
fn wrong_settings_are_refused() {
    let pr = Cubic::<Double>::new(0.0);
    let mut kept: Kept<Pc> = Kept::new();
    let mut z = start::<Double>(0.0, 0.01);
    let (o, k) = (opts(1e-28), KrylovOpts::default());
    assert!(newton_krylov::<Double, Quad, _, _>(&pr, &mut z, &o, &k, &mut kept, form).is_err());
    let k = KrylovOpts { eta_min: 1e-2, ..k };
    assert!(newton_krylov::<Double, Double, _, _>(&pr, &mut z, &o, &k, &mut kept, form).is_err());
    assert_eq!(kept.formed, 0);
}

/// Pass, written before the first run: from x = 0 with F = x^2 - 2, whose Jacobian there is zero, a solve ends
/// unconverged at the correction 0, and the correction's stop `tol_dz` does not take it for convergence. Control: from
/// x = 1 the same run converges, to sqrt 2 within `tol_dz`.
#[test]
fn a_solve_that_fails_does_not_end_the_run() {
    struct Square;
    let x = |z: &[&[f64]]| DD::new(z[0][0], z[1][0]);
    impl Problem<Double> for Square {
        fn len(&self) -> usize {
            1
        }
        fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<DD>, String> {
            let x = DD::new(z[0][0], z[1][0]);
            Ok(vec![x * x - DD::from_f64(2.0)])
        }
        fn jacobian(&self, _z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
            Err("a Newton-Krylov run takes no Jacobian".to_string())
        }
    }
    impl Jvp<Double> for Square {
        fn jvp(&self, z: &[&[f64]], v: &[&[f64]], _par: bool) -> Result<Vec<DD>, String> {
            Ok(vec![DD::new(z[0][0], z[1][0]).mul_f(2.0) * DD::new(v[0][0], v[1][0])])
        }
    }
    struct One;
    impl Factored<Double> for One {
        fn solve_neg(&self, r: &[DD]) -> Vec<DD> {
            vec![-r[0]]
        }
    }
    let run = |at: f64| {
        let mut z = vec![vec![at], vec![0.0]];
        let o = NewtonOpts {
            tol_dz: 1e-10,
            damping: Damping::Own,
            ..opts(1e-28)
        };
        let k = KrylovOpts::default();
        let rep =
            newton_krylov::<Double, Double, _, _>(&Square, &mut z, &o, &k, &mut Kept::new(), |_| Ok(One)).unwrap();
        (rep, x(&[&z[0], &z[1]]).hi)
    };
    let (rep, at) = run(0.0);
    assert!(!rep.converged, "{:?} at x = {at}", rep.stop);
    let (rep, at) = run(1.0);
    assert!(
        rep.converged && (at - 2f64.sqrt()).abs() <= 1e-10,
        "control: {:?} at x = {at}",
        rep.stop
    );
}
