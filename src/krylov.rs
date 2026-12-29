//! The Newton-Krylov method on a kept preconditioner: each step solves J dz = -F by [`gcr_in`] on exact
//! Jacobian-vector products, and the approximate factorization that preconditions it is formed once and used for as
//! long as it serves, over the steps of a run and over the runs that follow it.
//!
//! A solve that reaches [`GcrOpts::max_products`] unconverged has worn the preconditioner out: a new one is formed at
//! the step's iterate and the solve done again, so the caller chooses no number of steps to keep it for. This differs
//! from [`crate::gcr::newton_refined`] with [`crate::newton::reuse`], which forms one every so many steps and takes
//! the solve as it ends.
//!
//! Each solve goes only as far as its step needs, the inexact Newton method of Dembo, Eisenstat and Steihaug (SIAM J.
//! Numer. Anal. 19 (1982) 400): its residual must fall to eta |b| with eta = 0.1 tol / max |F|, the accuracy at which
//! the step's own error is below the run's tolerance, between [`KrylovOpts::eta_min`] and [`KrylovOpts::eta_max`].
//!
//! The Krylov vectors can be held in a precision K below the state's P ([`gcr_in`]).
use crate::gcr::{gcr_in, to, GcrInfo, GcrOpts};
use crate::newton::{newton_with, Factored, NewtonOpts, NewtonReport};
use crate::prec::{max_abs, parts};
use crate::Jvp;
use multidouble::precision::Precision;
use multidouble::simd::Native;
use std::cell::{Cell, RefCell};

/// The settings of [`newton_krylov`]
#[derive(Clone, Copy, Debug)]
pub struct KrylovOpts {
    /// The solves' settings; `res_tol` is set for each solve. `step_tol` 1e-12 by default: an error along a weak
    /// direction barely shows in the residual, so the change of the step has to settle as well.
    pub gcr: GcrOpts,
    /// the largest relative residual of a solve (1e-3)
    pub eta_max: f64,
    /// the smallest, above the rounding of the Krylov vectors' precision (1e-26)
    pub eta_min: f64,
}

impl Default for KrylovOpts {
    fn default() -> Self {
        KrylovOpts {
            gcr: GcrOpts {
                step_tol: 1e-12,
                ..GcrOpts::default()
            },
            eta_max: 1e-3,
            eta_min: 1e-26,
        }
    }
}

/// A preconditioner kept from solve to solve, and from one [`newton_krylov`] run to the next, with counts of the work
/// of every run so far
#[derive(Clone, Debug)]
pub struct Kept<F> {
    /// the preconditioner in hand; None forms one at the first solve
    pub factors: Option<F>,
    /// preconditioners formed
    pub formed: usize,
    pub solves: usize,
    pub products: usize,
    /// solves that ended unconverged on a preconditioner formed at their own iterate, their steps taken as they were
    /// (they do not stop a run by `tol_dz`)
    pub unconverged: usize,
}

impl<F> Kept<F> {
    pub fn new() -> Self {
        Kept::from(None)
    }
}

impl<F> Default for Kept<F> {
    fn default() -> Self {
        Kept::new()
    }
}

impl<F> From<Option<F>> for Kept<F> {
    fn from(factors: Option<F>) -> Self {
        Kept {
            factors,
            formed: 0,
            solves: 0,
            products: 0,
            unconverged: 0,
        }
    }
}

/// one iterate's Newton matrix: its solves are `gcr_in`'s on the products at z with the preconditioner in hand
struct Step<'a, Pr: ?Sized, F, G> {
    pr: &'a Pr,
    z: Vec<Vec<f64>>,
    kept: &'a RefCell<&'a mut Kept<F>>,
    form: &'a G,
    opts: &'a KrylovOpts,
    tol: f64,
    par: bool,
    /// whether the preconditioner in hand was formed at this z
    here: RefCell<bool>,
    /// whether the last solve converged
    converged: Cell<bool>,
}

impl<Pr: ?Sized, F, G> Step<'_, Pr, F, G> {
    fn renew(&self) -> Result<(), String>
    where
        G: Fn(&[&[f64]]) -> Result<F, String>,
    {
        let f = (self.form)(&parts(&self.z))?;
        let mut kept = self.kept.borrow_mut();
        kept.factors = Some(f);
        kept.formed += 1;
        *self.here.borrow_mut() = true;
        Ok(())
    }

    fn solve<P: Precision<Native>, K: Precision<Native>>(
        &self,
        b: &[K::Scalar],
        opts: &GcrOpts,
    ) -> Result<(Vec<P::Scalar>, GcrInfo), String>
    where
        Pr: Jvp<P>,
        F: Factored<P>,
    {
        let z = parts(&self.z);
        let apply = |u: &[P::Scalar]| {
            let up: Vec<Vec<f64>> = (0..P::PARTS)
                .map(|q| u.iter().map(|&v| P::part(v, q)).collect())
                .collect();
            let w = self.pr.jvp(&z, &parts(&up), self.par)?;
            Ok(w.into_iter().map(to::<P, K>).collect())
        };
        let kept = self.kept.borrow();
        let inner = kept.factors.as_ref().expect("a preconditioner in hand");
        let precond = |v: &[K::Scalar]| -> Result<Vec<P::Scalar>, String> {
            let v: Vec<P::Scalar> = v.iter().map(|&x| -to::<K, P>(x)).collect();
            inner.try_solve_neg(&v)
        };
        gcr_in::<P, K>(apply, precond, b, opts)
    }
}

/// `Step` for the Krylov precision K
struct StepIn<'a, K, Pr: ?Sized, F, G>(Step<'a, Pr, F, G>, std::marker::PhantomData<K>);

impl<P, K, Pr, F, G> Factored<P> for StepIn<'_, K, Pr, F, G>
where
    P: Precision<Native>,
    K: Precision<Native>,
    Pr: Jvp<P> + ?Sized,
    F: Factored<P>,
    G: Fn(&[&[f64]]) -> Result<F, String>,
{
    /// panics where `try_solve_neg` returns an error
    fn solve_neg(&self, r: &[P::Scalar]) -> Vec<P::Scalar> {
        self.try_solve_neg(r).expect("newton_krylov")
    }
    fn try_solve_neg(&self, r: &[P::Scalar]) -> Result<Vec<P::Scalar>, String> {
        let s = &self.0;
        let b: Vec<K::Scalar> = r.iter().map(|&v| to::<P, K>(-v)).collect();
        let eta = (0.1 * s.tol / max_abs::<P>(r)).max(s.opts.eta_min).min(s.opts.eta_max);
        let opts = GcrOpts {
            res_tol: eta,
            ..s.opts.gcr
        };
        if s.kept.borrow().factors.is_none() {
            s.renew()?;
        }
        let (mut x, mut info) = s.solve::<P, K>(&b, &opts)?;
        let mut products = info.products;
        if !info.converged && !*s.here.borrow() {
            s.renew()?;
            (x, info) = s.solve::<P, K>(&b, &opts)?;
            products += info.products;
        }
        let mut kept = s.kept.borrow_mut();
        kept.solves += 1;
        kept.products += products;
        kept.unconverged += !info.converged as usize;
        s.converged.set(info.converged);
        Ok(x)
    }
    fn last_converged(&self) -> bool {
        self.0.converged.get()
    }
}

/// Newton's method, damped as [`crate::newton::newton`], with each step solved by [`gcr_in`] on the exact
/// Jacobian-vector products of `pr` in P, the Krylov vectors in K (P itself, or a cheaper precision), preconditioned
/// by the factors of `kept`. `form` makes a preconditioner at a state: when `kept` has none, and when a solve ends
/// unconverged on one formed elsewhere, which is then done again. The steps are Newton's own to each solve's tolerance,
/// so the loop takes them as formed at their iterate. With the correction rule each trial's simplified correction is a
/// solve as well.
///
/// ```
/// use multisolver::krylov::{newton_krylov, Kept, KrylovOpts};
/// # use multisolver::newton::Factored;
/// # use multisolver::{Double, Jvp, NewtonOpts, Problem, DD};
/// # struct Sqrt2;
/// # impl Problem<Double> for Sqrt2 {
/// #     fn len(&self) -> usize { 1 }
/// #     fn residual(&self, z: &[&[f64]], _: bool) -> Result<Vec<DD>, String> {
/// #         let x = DD { hi: z[0][0], lo: z[1][0] };
/// #         Ok(vec![x * x - DD::from_f64(2.0)])
/// #     }
/// #     fn jacobian(&self, _: &[&[f64]], _: bool) -> Result<(Vec<Vec<f64>>, usize), String> { Err("none".into()) }
/// # }
/// # impl Jvp<Double> for Sqrt2 {
/// #     fn jvp(&self, z: &[&[f64]], v: &[&[f64]], _: bool) -> Result<Vec<DD>, String> {
/// #         Ok(vec![DD { hi: z[0][0], lo: z[1][0] }.mul_f(2.0) * DD { hi: v[0][0], lo: v[1][0] }])
/// #     }
/// # }
/// # struct Inverse(f64);
/// # impl Factored<Double> for Inverse {
/// #     fn solve_neg(&self, r: &[DD]) -> Vec<DD> { vec![-r[0].mul_f(self.0)] }
/// # }
/// // x^2 = 2 from x = 1, with 1 / (2 x) in f64 at the start as the preconditioner of every step
/// let mut z = vec![vec![1.0], vec![0.0]];
/// let mut kept = Kept::new();
/// let form = |z: &[&[f64]]| Ok(Inverse(0.5 / z[0][0]));
/// let opts = NewtonOpts::default();
/// let report = newton_krylov::<Double, Double, _, _>(&Sqrt2, &mut z, &opts, &KrylovOpts::default(), &mut kept, form).unwrap();
/// assert!(report.converged && kept.formed == 1 && z[0][0] == 2f64.sqrt());
/// ```
pub fn newton_krylov<P: Precision<Native>, K: Precision<Native>, Pr: Jvp<P> + ?Sized, F: Factored<P>>(
    pr: &Pr,
    z: &mut Vec<Vec<f64>>,
    opts: &NewtonOpts,
    krylov: &KrylovOpts,
    kept: &mut Kept<F>,
    form: impl Fn(&[&[f64]]) -> Result<F, String>,
) -> Result<NewtonReport, String> {
    if K::PARTS > P::PARTS {
        return Err("newton_krylov: the Krylov vectors in a wider precision than the state".to_string());
    }
    if !(krylov.eta_min > 0.0 && krylov.eta_min <= krylov.eta_max && krylov.eta_max < 1.0) {
        return Err(format!(
            "newton_krylov: 0 < eta_min <= eta_max < 1, not {:e} and {:e}",
            krylov.eta_min, krylov.eta_max
        ));
    }
    let kept = RefCell::new(kept);
    newton_with::<P, Pr, _>(pr, z, opts, |z| {
        Ok(StepIn::<K, _, _, _>(
            Step {
                pr,
                z: z.iter().map(|p| p.to_vec()).collect(),
                kept: &kept,
                form: &form,
                opts: krylov,
                tol: opts.tol,
                par: opts.par,
                here: RefCell::new(false),
                converged: Cell::new(false),
            },
            std::marker::PhantomData,
        ))
    })
}
