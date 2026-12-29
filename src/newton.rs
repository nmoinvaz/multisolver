//! Newton's method on F(z) = 0 in any precision, for any [`Problem`]: the step dz = -J^-1 F with the exact Jacobian
//! and a dense LU, and a damped loop.
//!
//! The default damping is affine covariant (Deuflhard, Newton Methods for Nonlinear Problems, Springer 2004, section
//! 3.3, the error-oriented global Newton method NLEQ-ERR). A trial z + lambda dz is accepted when its simplified
//! correction dz_bar = -J(z)^-1 F(z + lambda dz), formed with the old LU by one solve, passes the restricted
//! monotonicity test |dz_bar| < (1 - lambda / 4) |dz|. lambda is predicted from the last step's contraction and
//! corrected from the trial's. No scaling of the residual's rows changes these tests, so a problem whose rows differ by
//! orders of magnitude takes the steps of its unscaled copy. The residual rule, halving while max |F| does not fall,
//! is kept for comparison. Armijo's rule (Armijo, Pacific J. Math. 16 (1966) 1) halves until a merit of F, the 2-norm
//! unless the caller gives one ([`Hooks`]), falls by the fraction `armijo` lambda of itself, and stops when no
//! lambda passes. The trial's own correction rule (`Damping::Own`) halves until the Newton correction at the trial,
//! with factors formed there, is smaller than the step's, and carries those factors into the next step.
//!
//! [`newton_with_hooks`] runs any of the rules with the caller's merit and an observer of each step taken, which can
//! end the run (a stall test of the caller's own, its records of the steps).
//!
//! The corrections' norm is the 2-norm by default, in which the largest unknowns dominate. With
//! [`Scaling::Iterates`] it is NLEQ-ERR's scaled norm |v| = (sum_i (v_i / w_i)^2 / n)^(1/2), the weights
//! w_i = max(floor, (|z_i| + |z'_i|) / 2) formed anew at each step from its iterate z and the one before it z' (z'
//! = z at the first), as `nleqerr_rescale` of NLEQ_ERR forms them (Weimann, ZIB NewtonLib 2006, the code of
//! Deuflhard's book); the last step's corrections enter the next lambda's prediction in the new weights. Each unknown
//! is then measured relative to its size above the floor, so a problem whose unknowns differ by orders of magnitude
//! takes the steps of its copy in unknowns of one size, and `tol_dz` is a relative tolerance.
//!
//! The Newton matrix need not be factored in P: with the residual in P, factors of the Jacobian rounded to
//! double-double or f64 ([`Lowered`], [`newton_lowered`]) converge to P's accuracy linearly, at a contraction of
//! about cond(J) 2^-104 or 2^-53 per step (iterative refinement; Moler, J. ACM 14 (1967) 316).
use crate::prec::{first_non_finite, max_abs, nan_max, parts};
use crate::real::pow2;
use crate::Problem;
use multidouble::dd::DD;
use multidouble::linalg::DDLu;
use multidouble::precision::Precision;
use multidouble::simd::Native;
use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;

/// A Newton step at z: dz = -J^-1 F (PARTS part arrays), the residual F, the LU of J, and the seconds of the
/// residual, the Jacobian, the factorization and the solve.
pub struct Step<P: Precision<Native>> {
    pub dz: Vec<Vec<f64>>,
    pub f: Vec<P::Scalar>,
    pub lu: P::Lu,
    pub t: [f64; 4],
}

/// How [`newton`] damps its steps
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Damping {
    /// Deuflhard's error-oriented rule: the simplified correction must contract (the module's documentation)
    Correction,
    /// halve the step while max |F| does not fall, at most `max_halvings` times, then take it
    Residual,
    /// Armijo's rule: the first of lambda = 1, 1/2, ..., 2^-max_halvings whose residual is finite and whose merit
    /// (`Hooks::merit`, the 2-norm by default) is at most (1 - `armijo` lambda) times the merit at z; when none is,
    /// the loop stops with z unchanged ([`Stop::NoDecrease`])
    Armijo,
    /// The trial's own correction: the first of lambda = 1, 1/2, ..., 2^-max_halvings whose Newton correction at the
    /// trial, with the factors the source gives there (the trial's own Jacobian for fresh ones), is smaller than dz
    /// in the max norm, or whose max |F| is at most `tol`; when none is, the loop stops with z unchanged
    /// ([`Stop::Refused`]). Each trial costs a residual and a factorization, and the accepted one's factors and
    /// correction serve the next step. It accepts a full step that raises max |F| by orders of magnitude where the
    /// quadratic term lies along directions the next correction removes, and a step after which the Jacobian's weak
    /// directions have turned, which the simplified correction with the old factors refuses.
    Own,
}

/// The norm in which the correction rule measures its corrections (the module's documentation)
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scaling {
    /// the 2-norm of the unknowns as they are
    None,
    /// NLEQ-ERR's scaled norm, the weights w_i = max(floor, (|z_i| + |z'_i|) / 2) of each step's iterate z and the one
    /// before it z'; `floor` (a positive normal f64) is the size below which an unknown counts as small in absolute
    /// terms
    Iterates { floor: f64 },
}

/// The settings of [`newton`]
#[derive(Clone, Copy, Debug)]
pub struct NewtonOpts {
    /// stop when max |F| is at most this
    pub tol: f64,
    /// with the correction rule, also stop after a full step whose simplified correction has a norm at most this (0:
    /// off); unlike max |F| it does not depend on the rows' scaling, and with `Scaling::Iterates` it is relative. With
    /// the trial's own correction rule (`Damping::Own`), stop at an iterate whose correction has a max norm at most this.
    /// The correction of a solve that ended short ([`Factored::last_converged`]) does not stop the run.
    pub tol_dz: f64,
    /// The floor rule: a full step (lambda 1) of max |dz| at most `floor_dz` that cuts max |F| by less than this
    /// factor ends the run unconverged at the precision's floor ([`Stop::Floor`]), whether the damping takes it or
    /// refuses it. The correction rule halves a refused step of a larger cut as it does a longer step; Armijo's rule and
    /// the trial's own correction rule end the run there too. 10 is the usual factor, and 0 (the default) turns the rule
    /// off. Only a step with factors formed at its own iterate stops the run. A chord step that gains this little has
    /// its factors formed anew instead ([`newton_chord`], [`crate::ladder`]). [`newton_with`] takes every factorization
    /// it is given as formed at the step's iterate, so give it reused factors ([`reuse`]) only with the rule off. The
    /// rule assumes Newton's quadratic rate: factors whose linear contraction is above 1 / floor_cut (f64 factors of a
    /// Jacobian of condition above about 10^14) end the run early.
    pub floor_cut: f64,
    /// the floor rule's bound on the step, max |dz| over the unknowns (absolute, from the hi parts): a larger step is
    /// far from the solution, where a small cut is the damping's, not the floor's (default 1e-12)
    pub floor_dz: f64,
    /// The slow rule of the correction rule's loops, for a solve that is worth its cost only near a solution, as a
    /// continuation's is: this many steps in a row with new factors, each cutting max |F| by less than 10 while max |dz|
    /// is above `floor_dz`, end the run unconverged ([`Stop::Slow`]), before the next factorization. 0 (the default)
    /// turns the rule off. Steps with factors formed earlier are not counted; the count starts anew once max |F| is 10
    /// times below its value where the last new factors were formed.
    pub slow_steps: usize,
    /// Newton steps at most; a step retried with new factors, after old ones gained too little, counts once
    pub max_iter: usize,
    /// the correction rule's smallest lambda is 2^-max_halvings, below which it stops, not converged; the residual
    /// rule halves at most this many times
    pub max_halvings: usize,
    /// the correction rule's first lambda (1 for a mildly nonlinear problem)
    pub lambda0: f64,
    /// Armijo's rule's fraction of the merit a trial must remove per unit of lambda, in [0, 1) (default 1e-4)
    pub armijo: f64,
    pub damping: Damping,
    /// the correction rule's norm of the corrections
    pub scaling: Scaling,
    pub par: bool,
}

impl Default for NewtonOpts {
    fn default() -> Self {
        NewtonOpts {
            tol: 1e-28,
            tol_dz: 0.0,
            floor_cut: 0.0,
            floor_dz: 1e-12,
            slow_steps: 0,
            max_iter: 20,
            max_halvings: 10,
            lambda0: 1.0,
            armijo: 1e-4,
            damping: Damping::Correction,
            scaling: Scaling::None,
            par: true,
        }
    }
}

/// Why a damped loop stopped
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stop {
    /// max |F| at most `tol`
    Tol,
    /// a full step's simplified correction at most `tol_dz` (with `Damping::Own`, an iterate's correction)
    TolDz,
    /// The floor rule ([`NewtonOpts::floor_cut`]): a full step of max |dz| = `dz` cut max |F| by only `cut`. The step
    /// was taken when it lowered max |F| (cut > 1) and left out when the damping refused it. Max |F| at the end, the
    /// last of [`NewtonReport::fnorm`], is the floor reached, and [`NewtonReport::error_estimate`] the error there.
    Floor { cut: f64, dz: f64 },
    /// the slow rule ([`NewtonOpts::slow_steps`]): the last step cut max |F| by only `cut`, and was taken
    Slow { cut: f64 },
    /// the correction rule, or the trial's own correction rule, found no acceptable lambda above 2^-max_halvings
    Refused,
    /// a residual that is not finite, at the row [`NewtonReport::non_finite_row`]
    NotFinite,
    /// Armijo's rule found no lambda down to 2^-max_halvings that lowers the merit enough; z is the iterate the step
    /// would have left
    NoDecrease,
    /// the observer ([`Hooks::observe`]) ended the run after a step, at the step's iterate
    Observer,
    /// `max_iter` steps without another stop
    MaxIter,
}

/// What [`newton`] did: max |F| before each step and at the end, each step's lambda, the correction rule's
/// contraction theta = |dz_bar| / |dz| and simplified correction |dz_bar| = |J(z_k)^-1 F(z_(k+1))| (in the norm of
/// [`NewtonOpts::scaling`]) for each step taken (both empty with the residual and Armijo rules; with the trial's own
/// correction rule, `Damping::Own`, the new iterate's own correction in the max norm), the contraction its full step
/// would have, whether it converged, and why it stopped.
#[derive(Clone, Debug)]
pub struct NewtonReport {
    pub fnorm: Vec<f64>,
    pub scale: Vec<f64>,
    pub theta: Vec<f64>,
    /// theta of each step's full length, to second order in dz: theta itself where lambda = 1, and |dz_bar - (1 -
    /// lambda) dz| / (lambda^2 |dz|) of a damped step, whose simplified correction is (1 - lambda) dz plus lambda^2
    /// times the full step's (Deuflhard 2004, section 3.3). Of the new iterate's own correction (`Damping::Own`) the
    /// factor is lambda (2 - lambda).
    pub theta_full: Vec<f64>,
    pub dz_bar: Vec<f64>,
    pub converged: bool,
    pub stop: Stop,
    /// With [`Stop::NotFinite`], the index of the first entry of F that is NaN or infinite, in the order of
    /// [`Problem::residual`]'s result (the residual at the iterate, or the last trial's with the residual rule); None
    /// with any other stop.
    pub non_finite_row: Option<usize>,
}

impl NewtonReport {
    /// The error of the final iterate, |z - z*| in the norm of [`NewtonOpts::scaling`] (the 2-norm by default, a
    /// relative error with `Scaling::Iterates`), estimated by the last step's simplified correction
    /// |M^-1 F(z)|, formed with the step's factors M (Deuflhard, Newton Methods for Nonlinear Problems, Springer 2004).
    /// With the exact Jacobian's factors (`newton`), M approaches J(z*) and the correction equals -(z - z*) to first
    /// order. With factors frozen at another point or approximate (`newton_chord`, `reuse`, `newton_with`), it is
    /// M^-1 J(z*) times the error, which differs from the error by the factors' mismatch: for F(x) = x^2 - 1 from x = 2
    /// with J frozen at 4 it tends to half the error. None with the residual rule or without a step.
    pub fn error_estimate(&self) -> Option<f64> {
        self.dz_bar.last().copied()
    }

    /// The first step's contraction theta_0, a measure of the start's distance from the solution; 0 without a step or a
    /// contraction. A damped first step gives the one its full step would have ([`NewtonReport::theta_full`]).
    pub fn first_contraction(&self) -> f64 {
        self.theta_full.first().copied().unwrap_or(0.0)
    }

    pub(crate) fn new() -> Self {
        NewtonReport {
            fnorm: Vec::new(),
            scale: Vec::new(),
            theta: Vec::new(),
            theta_full: Vec::new(),
            dz_bar: Vec::new(),
            converged: false,
            stop: Stop::MaxIter,
            non_finite_row: None,
        }
    }
}

/// z + s dz in the precision, part by part, dz given as scalars
pub(crate) fn axpy<P: Precision<Native>>(z: &[&[f64]], dz: &[P::Scalar], s: f64) -> Vec<Vec<f64>> {
    let l = z[0].len();
    let mut out: Vec<Vec<f64>> = (0..P::PARTS).map(|_| vec![0.0; l]).collect();
    let sc = P::from_dd(DD::from_f64(s));
    let mut a = vec![0.0; P::PARTS];
    for i in 0..l {
        for q in 0..P::PARTS {
            a[q] = z[q][i];
        }
        let v = P::from_raw(&a) + sc * dz[i];
        for (q, o) in out.iter_mut().enumerate() {
            o[i] = P::part(v, q);
        }
    }
    out
}

/// the Euclidean norm of the scalars, from the hi parts of their double-double roundings, scaled by their largest
/// magnitude so that no square overflows; NaN when any is NaN
pub(crate) fn norm2<P: Precision<Native>>(v: &[P::Scalar]) -> f64 {
    let m = max_abs::<P>(v);
    if m == 0.0 || !m.is_finite() {
        return m;
    }
    m * v.iter().map(|&x| P::to_dd(x).hi / m).map(|x| x * x).sum::<f64>().sqrt()
}

/// NLEQ-ERR's weights of the step from z' to z, w_i = max(floor, (|z_i| + |z'_i|) / 2) from the hi parts, halved
/// before the sum so that it cannot overflow; None for the 2-norm
pub(crate) fn weights(scaling: Scaling, z: &[&[f64]], zp: &[&[f64]]) -> Option<Vec<f64>> {
    match scaling {
        Scaling::None => None,
        Scaling::Iterates { floor } => Some(
            z[0].iter()
                .zip(zp[0])
                .map(|(&a, &b)| floor.max(0.5 * a.abs() + 0.5 * b.abs()))
                .collect(),
        ),
    }
}

/// The norm of the correction rule: `norm2` without weights, else (sum_i (v_i / w_i)^2 / n)^(1/2) from the hi parts,
/// scaled by the largest |v_i / w_i| as `norm2`; NaN when any is NaN
pub(crate) fn wnorm<P: Precision<Native>>(v: &[P::Scalar], w: Option<&[f64]>) -> f64 {
    correction_norm::<P>(v, w, &mut Vec::new())
}

fn correction_norm<P: Precision<Native>>(v: &[P::Scalar], w: Option<&[f64]>, work: &mut Vec<f64>) -> f64 {
    if w.is_none() {
        return norm2::<P>(v);
    }
    norm_terms::<P>(v.iter().copied(), w, work)
}

/// Round each completed term once. Only its weighted high part is needed for the second pass.
fn norm_terms<P: Precision<Native>>(
    terms: impl ExactSizeIterator<Item = P::Scalar>,
    w: Option<&[f64]>,
    work: &mut Vec<f64>,
) -> f64 {
    work.clear();
    let n = w.map_or(terms.len(), |weights| terms.len().min(weights.len()));
    work.reserve(n);
    let mut m = 0.0;
    for (i, term) in terms.take(n).enumerate() {
        let a = P::to_dd(term).hi;
        let x = match w {
            Some(weights) => a / weights[i],
            None => a,
        };
        m = nan_max(m, x.abs());
        work.push(x);
    }
    if m == 0.0 || !m.is_finite() {
        return m;
    }
    let sum = work.iter().map(|&a| (a / m) * (a / m)).sum::<f64>();
    let mean = if w.is_some() { sum / n as f64 } else { sum };
    m * mean.sqrt()
}

/// The checks of `opts` that every damped loop makes
pub(crate) fn check_opts(opts: &NewtonOpts) -> Result<(), String> {
    if !(opts.lambda0 > 0.0 && opts.lambda0 <= 1.0) {
        return Err(format!("newton: lambda0 must lie in (0, 1], not {}", opts.lambda0));
    }
    // NaN fails the test; 1 would ask a full step to remove the whole merit
    if !(opts.armijo >= 0.0 && opts.armijo < 1.0) {
        return Err(format!("newton: armijo must lie in [0, 1), not {}", opts.armijo));
    }
    // 0.5^1074 is the smallest positive f64; past it the minimum step length would be zero
    if opts.max_halvings > 1074 {
        return Err(format!(
            "newton: max_halvings {} is beyond f64's range (at most 1074)",
            opts.max_halvings
        ));
    }
    // NaN fails each comparison
    let floor_ok = opts.floor_cut.is_finite() && opts.floor_cut >= 0.0 && opts.floor_dz >= 0.0;
    if !floor_ok {
        return Err(format!(
            "newton: floor_cut must be finite and floor_dz non-negative, not {} and {}",
            opts.floor_cut, opts.floor_dz
        ));
    }
    if opts.slow_steps > 0 && opts.damping != Damping::Correction {
        return Err("newton: slow_steps is a rule of the correction rule's loops".into());
    }
    if let Scaling::Iterates { floor } = opts.scaling {
        // a normal floor keeps every 1 / w_i finite
        if !(floor > 0.0 && floor.is_normal()) {
            return Err(format!(
                "newton: the scaling's floor must be a positive normal f64, not {floor}"
            ));
        }
    }
    Ok(())
}

/// -J^-1 r with the factored J
fn solve_neg<P: Precision<Native>>(lu: &P::Lu, r: &[P::Scalar]) -> Vec<P::Scalar> {
    let mut b: Vec<P::Scalar> = r.iter().map(|&v| -v).collect();
    P::lu_solve(lu, &mut b);
    b
}

/// A factored Newton matrix, exact or approximate: the loops' corrections -J^-1 r in P
pub trait Factored<P: Precision<Native>> {
    /// -J^-1 r
    fn solve_neg(&self, r: &[P::Scalar]) -> Vec<P::Scalar>;
    /// -J^-1 r, or the error of a solve that can fail, such as an iterative one that evaluates the problem
    /// ([`crate::gcr::Refined`]); the damped loops call this one
    fn try_solve_neg(&self, r: &[P::Scalar]) -> Result<Vec<P::Scalar>, String> {
        Ok(self.solve_neg(r))
    }
    /// Whether the last solve reached its tolerance, as a direct one always does. A small correction from an iterative
    /// solve that ended short says nothing of the distance to the root, so the loops' `tol_dz` does not stop on it.
    fn last_converged(&self) -> bool {
        true
    }
}

impl<P: Precision<Native>, F: Factored<P>> Factored<P> for Rc<F> {
    fn solve_neg(&self, r: &[P::Scalar]) -> Vec<P::Scalar> {
        (**self).solve_neg(r)
    }
    fn try_solve_neg(&self, r: &[P::Scalar]) -> Result<Vec<P::Scalar>, String> {
        (**self).try_solve_neg(r)
    }
    fn last_converged(&self) -> bool {
        (**self).last_converged()
    }
}

/// The exact Jacobian's LU in P
pub struct Exact<P: Precision<Native>>(pub P::Lu);

impl<P: Precision<Native>> Factored<P> for Exact<P> {
    fn solve_neg(&self, r: &[P::Scalar]) -> Vec<P::Scalar> {
        solve_neg::<P>(&self.0, r)
    }
}

/// The exact Jacobian of `pr` at z, factored
pub fn exact<P: Precision<Native>, Pr: Problem<P> + ?Sized>(
    pr: &Pr,
    z: &[&[f64]],
    par: bool,
) -> Result<Exact<P>, String> {
    let (c, ld) = pr.jacobian(z, par)?;
    Ok(Exact(P::lu_factor(pr.len(), ld, c, par)?))
}

/// The rounding of a Jacobian that [`Lowered`] factors
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lower {
    /// to double-double, its first two parts (the parts of a quad- or octo-double do not overlap): the factors of
    /// `DDLu::factor`, which leave Newton's error contracting by about cond(J) 2^-104 per step
    Double,
    /// to f64, its first part: the f64 LU of `DDLu::factor_f64`, which leaves a contraction of about cond(J) 2^-53
    F64,
}

/// A Newton matrix factored in double-double or in f64 for a residual in P: each solve -M^-1 r rounds r to
/// double-double, solves in double-double with the factors, and takes the result into P exactly. Since the
/// residual is P's, Newton's method converges to P's accuracy, linearly by the contraction of [`Lower`], at the cost
/// of a factorization in double-double or f64: at n = 256 a double-double LU costs about 1/20 of a quad-double one
/// and 1/120 of an octo-double one, an f64 LU about a sixth of a double-double one. With
/// [`crate::gcr::newton_refined`] it preconditions the exact steps. For P = `Double` and
/// `Lower::Double` the factors are `P::lu_factor`'s and the solves [`Exact`]'s, bit for bit.
pub struct Lowered(pub DDLu);

impl Lowered {
    /// The Jacobian given as `Problem::jacobian` returns it (part q of entry (i, j) at `c[q][j * ld + i]`, any number
    /// of parts), rounded by `to` and factored
    pub fn factor(n: usize, ld: usize, mut c: Vec<Vec<f64>>, to: Lower, par: bool) -> Result<Lowered, String> {
        if c.is_empty() {
            return Err("Lowered::factor: a Jacobian without parts".into());
        }
        let hi = std::mem::take(&mut c[0]);
        let lu = match to {
            Lower::Double => {
                let lo = c.get_mut(1).map_or_else(|| vec![0.0; hi.len()], std::mem::take);
                DDLu::factor(n, ld, hi, lo, par)?
            }
            Lower::F64 => DDLu::factor_f64(n, ld, hi, par)?,
        };
        Ok(Lowered(lu))
    }
}

impl<P: Precision<Native>> Factored<P> for Lowered {
    fn solve_neg(&self, r: &[P::Scalar]) -> Vec<P::Scalar> {
        let mut b: Vec<DD> = r.iter().map(|&v| -P::to_dd(v)).collect();
        self.0.solve(&mut b);
        b.into_iter().map(P::from_dd).collect()
    }
}

/// The exact Jacobian of `pr` at z, rounded by `to` and factored ([`Lowered`])
pub fn lowered<P: Precision<Native>, Pr: Problem<P> + ?Sized>(
    pr: &Pr,
    z: &[&[f64]],
    to: Lower,
    par: bool,
) -> Result<Lowered, String> {
    let (c, ld) = pr.jacobian(z, par)?;
    Lowered::factor(pr.len(), ld, c, to, par)
}

/// x in the precision Q: its leading min(P::PARTS, Q::PARTS) parts, exact when Q holds them all and otherwise
/// within the ulp of the last part kept, as the parts do not overlap
pub fn convert<P: Precision<Native>, Q: Precision<Native>>(x: P::Scalar) -> Q::Scalar {
    let k = P::PARTS.min(Q::PARTS);
    let mut p = [0.0f64; 8];
    for (q, v) in p.iter_mut().enumerate().take(k) {
        *v = P::part(x, q);
    }
    Q::new(&p[..k])
}

/// A Newton matrix factored in the precision Q for a residual in P: each solve -M^-1 r takes r to Q ([`convert`]),
/// solves there with `Q::lu_solve` and takes the result back to P. Each step then contracts Newton's error by about
/// cond(J) times Q's rounding: with Q = `Quad` for P = `Octo`, by cond(J) 2^-209, where double-double factors
/// ([`Lowered`]) stall once cond(J) 2^-104 nears 1.
pub struct FactorsIn<Q: Precision<Native>>(pub Q::Lu);

impl<Q: Precision<Native>> FactorsIn<Q> {
    /// The Jacobian given as `Problem::jacobian` returns it (part q of entry (i, j) at `c[q][j * ld + i]`, any number
    /// of parts), its entries taken to Q's parts (the leading ones kept, or zero parts added) and factored by
    /// `Q::lu_factor`
    pub fn factor(n: usize, ld: usize, mut c: Vec<Vec<f64>>, par: bool) -> Result<Self, String> {
        let Some(len) = c.first().map(Vec::len) else {
            return Err("FactorsIn::factor: a Jacobian without parts".into());
        };
        c.truncate(Q::PARTS);
        c.resize(Q::PARTS, vec![0.0; len]);
        Ok(FactorsIn(Q::lu_factor(n, ld, c, par)?))
    }
}

impl<P: Precision<Native>, Q: Precision<Native>> Factored<P> for FactorsIn<Q> {
    fn solve_neg(&self, r: &[P::Scalar]) -> Vec<P::Scalar> {
        let mut b: Vec<Q::Scalar> = r.iter().map(|&v| -convert::<P, Q>(v)).collect();
        Q::lu_solve(&self.0, &mut b);
        b.into_iter().map(convert::<Q, P>).collect()
    }
}

/// A factorization reused for `every` steps: the returned closure calls `factor` at the first step and again every
/// `every` steps, and hands out the last factors in between. The loops of [`newton_with`] call it once per step, so
/// with it they run Shamanskii's method, the chord method for `every` at least the step count (Kelley, Iterative
/// Methods for Linear and Nonlinear Equations, SIAM 1995, section 5.4). Each reuse saves a Jacobian and a
/// factorization, and the steps within a run converge linearly, contracting by about the change of J since its
/// factorization. `every` is at least 1.
pub fn reuse<F>(
    every: usize,
    factor: impl Fn(&[&[f64]]) -> Result<F, String>,
) -> impl Fn(&[&[f64]]) -> Result<Rc<F>, String> {
    assert!(every >= 1, "reuse: every must be at least 1");
    let last: RefCell<Option<(usize, Rc<F>)>> = RefCell::new(None);
    move |z| {
        let mut last = last.borrow_mut();
        if let Some((uses, f)) = last.as_mut() {
            if *uses < every {
                *uses += 1;
                return Ok(f.clone());
            }
        }
        let f = Rc::new(factor(z)?);
        *last = Some((1, f.clone()));
        Ok(f)
    }
}

/// The Newton step at z.
pub fn newton_step<P: Precision<Native>, Pr: Problem<P> + ?Sized>(
    pr: &Pr,
    z: &[&[f64]],
    par: bool,
) -> Result<Step<P>, String> {
    let l = pr.len();
    let mut t = [0.0f64; 4];
    let t0 = Instant::now();
    let f = pr.residual(z, par)?;
    t[0] = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let (c, ld) = pr.jacobian(z, par)?;
    t[1] = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let lu = P::lu_factor(l, ld, c, par)?;
    t[2] = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let b = solve_neg::<P>(&lu, &f);
    t[3] = t0.elapsed().as_secs_f64();
    let dz = (0..P::PARTS)
        .map(|q| b.iter().map(|&v| P::part(v, q)).collect())
        .collect();
    Ok(Step { dz, f, lu, t })
}

/// Newton's method from z (PARTS part arrays, updated in place), damped by `opts.damping`. A residual that is not
/// finite (NaN or infinite) is never converged: at the start of a step it stops the method; in a trial it fails
/// the correction rule's test (a NaN theta), and stops the residual rule if its last halving still has one.
pub fn newton<P: Precision<Native>, Pr: Problem<P> + ?Sized>(
    pr: &Pr,
    z: &mut Vec<Vec<f64>>,
    opts: &NewtonOpts,
) -> Result<NewtonReport, String> {
    newton_with::<P, Pr, _>(pr, z, opts, |z| exact::<P, Pr>(pr, z, opts.par))
}

/// Newton's method with the exact Jacobian formed and factored only every `every` steps and reused in between
/// ([`reuse`]): Shamanskii's method, the chord method for `every` >= `opts.max_iter`, and `newton` bit for bit for
/// `every` = 1. Damped by `opts.damping` as `newton`, the correction rule's simplified corrections solved with the
/// step's factors. With the floor rule on, a reused factorization that gains too little is formed anew at the next
/// step rather than ending the run.
pub fn newton_chord<P: Precision<Native>, Pr: Problem<P> + ?Sized>(
    pr: &Pr,
    z: &mut Vec<Vec<f64>>,
    opts: &NewtonOpts,
    every: usize,
) -> Result<NewtonReport, String> {
    if every == 0 {
        return Err("newton_chord: every must be at least 1".into());
    }
    check_opts(opts)?;
    let mut src = Chord {
        every,
        factor: |z: &[&[f64]]| exact::<P, Pr>(pr, z, opts.par),
        last: None,
        stale: false,
    };
    damped::<P, Pr, Rc<Exact<P>>>(pr, z, opts, &mut src, None, &mut Hooks::default())
}

/// The factors of [`newton_chord`]: those of `reuse`, formed at the first step and every `every` steps, and at once
/// when the floor rule finds them stale; fresh only when formed at the step's iterate
struct Chord<G, F> {
    every: usize,
    factor: G,
    last: Option<(usize, Rc<F>)>,
    stale: bool,
}

impl<P: Precision<Native>, F: Factored<P>, G: Fn(&[&[f64]]) -> Result<F, String>> Source<P, Rc<F>> for Chord<G, F> {
    fn get(&mut self, z: &[&[f64]]) -> Result<(Rc<F>, bool), String> {
        if !self.stale {
            if let Some((uses, f)) = self.last.as_mut() {
                if *uses < self.every {
                    *uses += 1;
                    return Ok((f.clone(), false));
                }
            }
        }
        let f = Rc::new((self.factor)(z)?);
        self.last = Some((1, f.clone()));
        self.stale = false;
        Ok((f, true))
    }
    fn stale(&mut self) {
        self.stale = true;
    }
}

/// Newton's method, damped as `newton`, with the exact Jacobian rounded by `to` and factored in double-double or f64
/// at each step ([`Lowered`]): for P = `Quad` or `Octo` it converges to P's accuracy in about as many steps, each at a
/// fraction of the cost.
pub fn newton_lowered<P: Precision<Native>, Pr: Problem<P> + ?Sized>(
    pr: &Pr,
    z: &mut Vec<Vec<f64>>,
    opts: &NewtonOpts,
    to: Lower,
) -> Result<NewtonReport, String> {
    newton_with::<P, Pr, _>(pr, z, opts, |z| lowered::<P, Pr>(pr, z, to, opts.par))
}

/// The damped loop of `newton` with the Newton matrix that `factor` forms and factors at each step's z: the exact
/// Jacobian for `newton`, an approximate one for a mixed-precision Newton (an f64 Jacobian with the residual in P).
pub fn newton_with<P: Precision<Native>, Pr: Problem<P> + ?Sized, F: Factored<P>>(
    pr: &Pr,
    z: &mut Vec<Vec<f64>>,
    opts: &NewtonOpts,
    factor: impl Fn(&[&[f64]]) -> Result<F, String>,
) -> Result<NewtonReport, String> {
    check_opts(opts)?;
    damped::<P, Pr, F>(pr, z, opts, &mut Fresh(factor), None, &mut Hooks::default())
}

/// A projection of the state onto a manifold the caller solves itself (P::PARTS part arrays, changed in place), such
/// as an end's data put back on the equations it must meet
pub type Project<'a> = &'a dyn Fn(&mut Vec<Vec<f64>>) -> Result<(), String>;

/// `newton_with` with the projection `project` applied to the start and to every trial (and so to every iterate)
/// before its residual. A trial's simplified correction includes the projection's displacement, the vector from the
/// trial to the next simplified iterate, so that the correction rule's test sees a projection that moves the point
/// away from the root. The identity gives `newton_with`'s steps, bit for bit. A projection may move a point only above
/// a switch of its own (it sees the point, not its residual), as hp's ElimO projects only above its max |F| switch.
pub fn newton_with_projection<P: Precision<Native>, Pr: Problem<P> + ?Sized, F: Factored<P>>(
    pr: &Pr,
    z: &mut Vec<Vec<f64>>,
    opts: &NewtonOpts,
    factor: impl Fn(&[&[f64]]) -> Result<F, String>,
    project: impl Fn(&mut Vec<Vec<f64>>) -> Result<(), String>,
) -> Result<NewtonReport, String> {
    check_opts(opts)?;
    damped::<P, Pr, F>(pr, z, opts, &mut Fresh(factor), Some(&project), &mut Hooks::default())
}

/// A step a damped loop took, as the observer sees it ([`Hooks::observe`])
pub struct StepEvent<'a, P: Precision<Native>> {
    /// the step's index among those taken, from 0
    pub it: usize,
    /// max |F| at the iterate the step left
    pub fnorm: f64,
    /// max |F| at the iterate it reached
    pub fnorm_new: f64,
    /// lambda: the step was lambda dz
    pub lam: f64,
    /// the full correction dz
    pub dz: &'a [P::Scalar],
    /// the iterate reached (P::PARTS part arrays) and its residual
    pub z: &'a [Vec<f64>],
    pub f: &'a [P::Scalar],
    /// whether the step's factors were formed at the iterate it left
    pub fresh: bool,
}

/// The merit of a residual for Armijo's rule ([`Hooks::merit`])
pub type Merit<'a, P> = &'a dyn Fn(&[<P as Precision<Native>>::Scalar]) -> f64;

/// An observer of the steps taken ([`Hooks::observe`]): true to go on
pub type Observe<'a, P> = &'a mut dyn FnMut(&StepEvent<P>) -> bool;

/// What the caller adds to a damped loop ([`newton_with_hooks`]); the default adds nothing
pub struct Hooks<'a, P: Precision<Native>> {
    /// the merit of a residual for Armijo's rule, the 2-norm when None. A trial whose residual is not finite fails
    /// the rule whatever its merit.
    pub merit: Option<Merit<'a, P>>,
    /// called after each step taken, before the loop's own tests of the new iterate; false ends the run there
    /// ([`Stop::Observer`])
    pub observe: Option<Observe<'a, P>>,
}

impl<P: Precision<Native>> Default for Hooks<'_, P> {
    fn default() -> Self {
        Hooks {
            merit: None,
            observe: None,
        }
    }
}

impl<P: Precision<Native>> Hooks<'_, P> {
    /// the merit of f for Armijo's rule
    fn merit_of(&self, f: &[P::Scalar]) -> f64 {
        match self.merit {
            Some(m) => m(f),
            None => norm2::<P>(f),
        }
    }

    /// the observer's word on a step taken: true to go on (always, without an observer)
    fn go_on(&mut self, ev: StepEvent<P>) -> bool {
        match self.observe.as_mut() {
            Some(o) => o(&ev),
            None => true,
        }
    }
}

/// `newton_with` with the caller's hooks: the merit of Armijo's rule and an observer of each step taken
pub fn newton_with_hooks<P: Precision<Native>, Pr: Problem<P> + ?Sized, F: Factored<P>>(
    pr: &Pr,
    z: &mut Vec<Vec<f64>>,
    opts: &NewtonOpts,
    factor: impl Fn(&[&[f64]]) -> Result<F, String>,
    mut hooks: Hooks<P>,
) -> Result<NewtonReport, String> {
    check_opts(opts)?;
    damped::<P, Pr, F>(pr, z, opts, &mut Fresh(factor), None, &mut hooks)
}

/// `newton_with_hooks` with the caller's source of factors: each step takes the factors of `src.get`. A step refused
/// with factors that were not fresh is taken again from z with the next ones, once per iterate and without counting
/// against `max_iter`; a slow step accepted with them counts, and the next iterate gets new factors (the [`Source`]
/// contract). The step's [`StepEvent::fresh`] tells the observer which factors it took.
pub fn newton_with_source<P: Precision<Native>, Pr: Problem<P> + ?Sized, F: Factored<P>>(
    pr: &Pr,
    z: &mut Vec<Vec<f64>>,
    opts: &NewtonOpts,
    src: &mut impl Source<P, F>,
    mut hooks: Hooks<P>,
) -> Result<NewtonReport, String> {
    check_opts(opts)?;
    damped::<P, Pr, F>(pr, z, opts, src, None, &mut hooks)
}

/// b - a as scalars of P, a and b part arrays
fn displacement<P: Precision<Native>>(b: &[Vec<f64>], a: &[Vec<f64>]) -> Vec<P::Scalar> {
    let mut x = vec![0.0; P::PARTS];
    let mut y = vec![0.0; P::PARTS];
    (0..a[0].len())
        .map(|i| {
            for q in 0..P::PARTS {
                x[q] = b[q][i];
                y[q] = a[q][i];
            }
            P::from_raw(&x) - P::from_raw(&y)
        })
        .collect()
}

/// The factors a damped loop takes at each step, and whether they were formed at the step's iterate (fresh). Factors
/// that are not fresh may be any approximation of the Jacobian at z: kept from an earlier step, or formed at z more
/// cheaply. Where the loop refuses a step with them (no decrease with Armijo's rule, a correction the restricted test
/// refuses, or a full step the floor rule leaves out), it calls `stale` and takes the step again from z with the
/// factors of the next `get`. That retry does not count against `max_iter`, and an iterate has one: a second refusal
/// there ends the run as a refusal with fresh factors does. A slow full step the floor rule accepts counts as a step,
/// and `stale` then asks for new factors at the next iterate ([`newton_with_source`]).
pub trait Source<P: Precision<Native>, F: Factored<P>> {
    /// the factors for the step at z
    fn get(&mut self, z: &[&[f64]]) -> Result<(F, bool), String>;
    /// the factors in hand gained too little: the next `get` forms new ones
    fn stale(&mut self);
}

/// factors formed at every step's iterate
struct Fresh<G>(G);

impl<P: Precision<Native>, F: Factored<P>, G: Fn(&[&[f64]]) -> Result<F, String>> Source<P, F> for Fresh<G> {
    fn get(&mut self, z: &[&[f64]]) -> Result<(F, bool), String> {
        Ok(((self.0)(z)?, true))
    }
    fn stale(&mut self) {}
}

/// The damped loop of `opts.damping` with the factors of `src`, the projection `proj` and the caller's hooks
pub(crate) fn damped<P: Precision<Native>, Pr: Problem<P> + ?Sized, F: Factored<P>>(
    pr: &Pr,
    z: &mut Vec<Vec<f64>>,
    opts: &NewtonOpts,
    src: &mut impl Source<P, F>,
    proj: Option<Project>,
    hooks: &mut Hooks<P>,
) -> Result<NewtonReport, String> {
    if let Some(p) = proj {
        p(z)?;
    }
    match opts.damping {
        Damping::Correction => newton_correction::<P, Pr, F>(pr, z, opts, src, proj, hooks),
        Damping::Residual | Damping::Armijo => newton_residual::<P, Pr, F>(pr, z, opts, src, proj, hooks),
        Damping::Own => newton_own::<P, Pr, F>(pr, z, opts, src, proj, hooks),
    }
}

/// The floor rule's test of a full step that took max |F| from f0 to f1 with corrections dz: (cut, max |dz|) when
/// the rule is on, f1 is finite and above `tol`, and the cut f0 / f1 is below `floor_cut`
pub(crate) fn slow<P: Precision<Native>>(opts: &NewtonOpts, f0: f64, f1: f64, dz: &[P::Scalar]) -> Option<(f64, f64)> {
    let cut = f0 / f1;
    // a NaN cut gains too little
    let small = matches!(cut.partial_cmp(&opts.floor_cut), Some(std::cmp::Ordering::Less) | None);
    (opts.floor_cut > 0.0 && f1.is_finite() && f1 > opts.tol && small).then(|| (cut, max_abs::<P>(dz)))
}

/// The cut of max |F| below which a step is slow ([`NewtonOpts::slow_steps`])
const SLOW_CUT: f64 = 10.0;

/// The slow rule's count ([`NewtonOpts::slow_steps`]): the slow steps with new factors in a row, and max |F| where the
/// last new factors were formed
#[derive(Default)]
pub(crate) struct SlowCount {
    row: usize,
    from: f64,
}

impl SlowCount {
    /// Counts a step taken from max |F| = f0 to f1 with corrections dz, its factors formed at its iterate (`fresh`) or
    /// earlier, and returns the stop when the rule ends the run
    pub(crate) fn step<P: Precision<Native>>(
        &mut self,
        opts: &NewtonOpts,
        (f0, f1): (f64, f64),
        dz: &[P::Scalar],
        fresh: bool,
    ) -> Option<Stop> {
        if opts.slow_steps == 0 {
            return None;
        }
        if fresh {
            self.from = f0;
        }
        let cut = self.from / f1;
        if cut >= SLOW_CUT || f1 <= opts.tol || max_abs::<P>(dz) <= opts.floor_dz {
            self.row = 0;
        } else if fresh {
            self.row += 1;
        }
        (fresh && self.row >= opts.slow_steps).then_some(Stop::Slow { cut })
    }
}

/// The error-oriented global Newton method (Deuflhard 2004, section 3.3.3): the prediction `lambda = min(1,
/// |dz_prev| |dz_bar_prev| lambda_prev / (|dz_bar_prev - dz| |dz|))`, the trial's estimate `mu = lambda^2 |dz| / (2
/// |dz_bar - (1 - lambda) dz|)`, a trial accepted when `theta < 1 - lambda / 4` and otherwise retried at
/// `min(mu, lambda / 2)`, and one retry per step at `min(1, mu)` when that is 4 lambda or more, all norms those of
/// `opts.scaling` at the step.
///
/// The floor rule ([`NewtonOpts::floor_cut`]) ends the loop at a full step of max |dz| at most `floor_dz` that gains
/// too little, taken when it passes the test, else left out with no halvings. With factors not formed at the step's
/// iterate it marks them stale instead, so that the next step forms new ones. A refused step with such factors is
/// left out and retried from the same iterate.
fn newton_correction<P: Precision<Native>, Pr: Problem<P> + ?Sized, F: Factored<P>>(
    pr: &Pr,
    z: &mut Vec<Vec<f64>>,
    opts: &NewtonOpts,
    src: &mut impl Source<P, F>,
    proj: Option<Project>,
    hooks: &mut Hooks<P>,
) -> Result<NewtonReport, String> {
    let mut rep = NewtonReport::new();
    let mut f = pr.residual(&parts(z), opts.par)?;
    let mut prev: Prev<P> = None;
    // the iterate before z, for the weights; z itself at the start
    let mut zp = z.clone();
    // the steps counted against max_iter: a retry with new factors that took no step gives its pass back
    let mut passes = 0;
    // whether this iterate's step was already retried: one retry per iterate
    let mut retried = false;
    let mut slow_count = SlowCount::default();
    while passes < opts.max_iter {
        passes += 1;
        let fmax = max_abs::<P>(&f);
        rep.fnorm.push(fmax);
        if !fmax.is_finite() {
            rep.stop = Stop::NotFinite;
            rep.non_finite_row = first_non_finite::<P>(&f);
            return Ok(rep);
        }
        if fmax <= opts.tol {
            rep.converged = true;
            rep.stop = Stop::Tol;
            return Ok(rep);
        }
        let (lu, fresh) = src.get(&parts(z))?;
        let w = weights(opts.scaling, &parts(z), &parts(&zp));
        let t = match correction_step::<P, Pr, F>(pr, &parts(z), &f, &lu, &prev, w.as_deref(), opts, proj)? {
            Trial::Taken(t) => t,
            Trial::Refused | Trial::Floor { .. } if !fresh && !retried => {
                // old factors: the step again from z with new ones (one entry of fnorm per step taken)
                src.stale();
                rep.fnorm.pop();
                prev = None;
                passes -= 1;
                retried = true;
                continue;
            }
            Trial::Refused => {
                rep.fnorm.push(fmax);
                rep.stop = Stop::Refused;
                return Ok(rep);
            }
            Trial::Floor { cut, dz } => {
                rep.fnorm.push(fmax);
                rep.stop = Stop::Floor { cut, dz };
                return Ok(rep);
            }
        };
        rep.scale.push(t.lam);
        rep.theta.push(t.theta);
        rep.theta_full.push(t.full);
        rep.dz_bar.push(t.nbar);
        zp = std::mem::replace(z, t.zt);
        f = t.ft;
        retried = false;
        if hooks.observe.is_some() {
            let fnew = max_abs::<P>(&f);
            let ev = StepEvent {
                it: rep.scale.len() - 1,
                fnorm: fmax,
                fnorm_new: fnew,
                lam: t.lam,
                dz: &t.dz,
                z,
                f: &f,
                fresh,
            };
            if !hooks.go_on(ev) {
                rep.fnorm.push(fnew);
                rep.stop = Stop::Observer;
                return Ok(rep);
            }
        }
        if opts.tol_dz > 0.0 && t.lam == 1.0 && t.nbar <= opts.tol_dz && lu.last_converged() {
            rep.fnorm.push(max_abs::<P>(&f));
            rep.converged = true;
            rep.stop = Stop::TolDz;
            return Ok(rep);
        }
        let fnew = max_abs::<P>(&f);
        // counted before the floor rule's early ends, since a step with old factors can start the count anew
        let slow_stop = slow_count.step::<P>(opts, (fmax, fnew), &t.dz, fresh);
        if t.lam == 1.0 {
            match slow::<P>(opts, fmax, fnew, &t.dz) {
                Some(_) if !fresh => {
                    src.stale();
                    prev = None;
                    continue;
                }
                Some((cut, dz)) if dz <= opts.floor_dz => {
                    rep.fnorm.push(fnew);
                    rep.stop = Stop::Floor { cut, dz };
                    return Ok(rep);
                }
                _ => {}
            }
        }
        if let Some(stop) = slow_stop {
            rep.fnorm.push(fnew);
            rep.stop = stop;
            return Ok(rep);
        }
        prev = Some((t.dz, t.bar, t.lam));
    }
    let fmax = max_abs::<P>(&f);
    rep.fnorm.push(fmax);
    rep.converged = fmax <= opts.tol;
    rep.stop = if rep.converged { Stop::Tol } else { Stop::MaxIter };
    Ok(rep)
}

/// A step of the correction rule taken from z: its lambda, the Newton correction dz, the trial state z + lambda dz
/// and its residual, and the trial's simplified correction dz_bar, |dz_bar|, theta = |dz_bar| / |dz| and theta of the
/// full step ([`NewtonReport::theta_full`])
pub(crate) struct Taken<P: Precision<Native>> {
    pub lam: f64,
    pub dz: Vec<P::Scalar>,
    pub zt: Vec<Vec<f64>>,
    pub ft: Vec<P::Scalar>,
    pub bar: Vec<P::Scalar>,
    pub nbar: f64,
    pub theta: f64,
    pub full: f64,
}

/// The outcome of one step of the correction rule
pub(crate) enum Trial<P: Precision<Native>> {
    Taken(Taken<P>),
    /// no lambda above 2^-max_halvings passed the test
    Refused,
    /// the full step, of max |dz| = dz, refused and cutting max |F| by only `cut` (`NewtonOpts::floor_cut`)
    Floor {
        cut: f64,
        dz: f64,
    },
}

/// dz, dz_bar and lambda of the last step taken, from which the correction rule predicts the next lambda
pub(crate) type Prev<P> = Option<(
    Vec<<P as Precision<Native>>::Scalar>,
    Vec<<P as Precision<Native>>::Scalar>,
    f64,
)>;

/// One step of the correction rule from z, where the residual is f and `lu` the factors: the trials of
/// `newton_correction`'s documentation until one is accepted, `Trial::Refused` once lambda falls below
/// 2^-max_halvings, and `Trial::Floor` at once when the first trial is the full step, it is refused, max |dz| is at
/// most `floor_dz`, and it gains too little by the floor rule (`slow`); the norms are `wnorm`'s with the weights w (the
/// last step's corrections among them, as NLEQ-ERR rescales them)
#[allow(clippy::too_many_arguments)]
pub(crate) fn correction_step<P: Precision<Native>, Pr: Problem<P> + ?Sized, F: Factored<P>>(
    pr: &Pr,
    z: &[&[f64]],
    f: &[P::Scalar],
    lu: &F,
    prev: &Prev<P>,
    w: Option<&[f64]>,
    opts: &NewtonOpts,
    proj: Option<Project>,
) -> Result<Trial<P>, String> {
    // 2^-max_halvings, which rounds to zero past 2^-1074
    let lam_min = if opts.max_halvings > 1074 {
        0.0
    } else {
        pow2(-(opts.max_halvings as i32))
    };
    let dz = lu.try_solve_neg(f)?;
    let mut work = Vec::new();
    let ndz = correction_norm::<P>(&dz, w, &mut work);
    let mut lam = match prev {
        None => opts.lambda0,
        Some((dz0, bar0, lam0)) => {
            let diff = bar0.iter().zip(&dz).map(|(&a, &b)| a - b);
            let n0 = correction_norm::<P>(dz0, w, &mut work);
            let nbar0 = correction_norm::<P>(bar0, w, &mut work);
            let mu = n0 * nbar0 * lam0 / (norm_terms::<P>(diff, w, &mut work) * ndz);
            if mu.is_nan() {
                1.0
            } else {
                mu.min(1.0)
            }
        }
    };
    let mut raised = false;
    let mut first = true;
    loop {
        if lam.is_nan() || lam < lam_min || lam == 0.0 {
            return Ok(Trial::Refused);
        }
        let mut zt = axpy::<P>(z, &dz, lam);
        // the projection's displacement, counted in the simplified correction
        let disp = match proj {
            Some(p) => {
                let before = zt.clone();
                p(&mut zt)?;
                Some(displacement::<P>(&zt, &before))
            }
            None => None,
        };
        let ft = pr.residual(&parts(&zt), opts.par)?;
        let mut bar = lu.try_solve_neg(&ft)?;
        if let Some(d) = disp {
            bar.iter_mut().zip(d).for_each(|(b, d)| *b = *b + d);
        }
        let nbar = correction_norm::<P>(&bar, w, &mut work);
        let theta = nbar / ndz;
        let rest = P::from_dd(DD::from_f64(1.0 - lam));
        let d = bar.iter().zip(&dz).map(|(&b, &d)| b - d * rest);
        let nd = norm_terms::<P>(d, w, &mut work);
        let mu = 0.5 * ndz * lam * lam / nd;
        if theta.is_nan() || theta >= 1.0 - lam / 4.0 {
            if first && lam == 1.0 {
                match slow::<P>(opts, max_abs::<P>(f), max_abs::<P>(&ft), &dz) {
                    Some((cut, dz)) if dz <= opts.floor_dz => return Ok(Trial::Floor { cut, dz }),
                    _ => {}
                }
            }
            first = false;
            lam = mu.min(lam / 2.0);
            continue;
        }
        let lam_new = mu.min(1.0);
        if !raised && lam < 1.0 && lam_new >= 4.0 * lam {
            raised = true;
            lam = lam_new;
            continue;
        }
        return Ok(Trial::Taken(Taken {
            lam,
            dz,
            zt,
            ft,
            bar,
            nbar,
            theta,
            full: if lam == 1.0 { theta } else { nd / ndz / (lam * lam) },
        }));
    }
}

/// The residual rule: steps halved while max |F| does not fall, at most `max_halvings` times, then taken. Armijo's
/// rule: steps halved until the merit falls enough (`Damping::Armijo`), and none taken when no halving passes.
///
/// The floor rule ([`NewtonOpts::floor_cut`]) ends the loop at a full step of max |dz| at most `floor_dz` that gains
/// too little, taken when it lowered max |F| (passed Armijo's test, with that rule). When it did not, the step is left
/// out and no halvings follow. With factors not formed at the step's iterate the rule marks them stale instead, so the
/// next step forms new ones, and a full step they leave without a fall is left out without halvings. Armijo's rule
/// also retries with new factors a step whose old ones found no decrease.
fn newton_residual<P: Precision<Native>, Pr: Problem<P> + ?Sized, F: Factored<P>>(
    pr: &Pr,
    z: &mut Vec<Vec<f64>>,
    opts: &NewtonOpts,
    src: &mut impl Source<P, F>,
    proj: Option<Project>,
    hooks: &mut Hooks<P>,
) -> Result<NewtonReport, String> {
    let armijo = opts.damping == Damping::Armijo;
    let mut rep = NewtonReport::new();
    // the residual at z, kept from the trial that reached z
    let mut f = pr.residual(&parts(z), opts.par)?;
    let mut fn0 = max_abs::<P>(&f);
    // Armijo's merit at z, likewise
    let mut m0 = if armijo { hooks.merit_of(&f) } else { f64::NAN };
    let floor_on = opts.floor_cut > 0.0;
    // the steps counted against max_iter: a retry with new factors that took no step gives its pass back
    let mut passes = 0;
    // whether this iterate's step was already retried: one retry per iterate
    let mut retried = false;
    while passes < opts.max_iter {
        passes += 1;
        rep.fnorm.push(fn0);
        if !fn0.is_finite() {
            rep.stop = Stop::NotFinite;
            rep.non_finite_row = first_non_finite::<P>(&f);
            return Ok(rep);
        }
        if fn0 <= opts.tol {
            rep.converged = true;
            rep.stop = Stop::Tol;
            return Ok(rep);
        }
        let (lu, fresh) = src.get(&parts(z))?;
        let dz = lu.try_solve_neg(&f)?;
        // the floor rule looks at the full step alone, with no halvings, for a small step or for old factors not yet
        // retried at this iterate (once the retry is spent they are damped as fresh ones)
        let full_only = floor_on && ((!fresh && !retried) || max_abs::<P>(&dz) <= opts.floor_dz);
        let mut s = 1.0;
        let (mut zn, mut ft, mut fnn);
        let mut mt = f64::NAN;
        let mut h = 0;
        let fell = loop {
            zn = axpy::<P>(&parts(z), &dz, s);
            if let Some(p) = proj {
                p(&mut zn)?;
            }
            ft = pr.residual(&parts(&zn), opts.par)?;
            fnn = max_abs::<P>(&ft);
            let fell = if armijo {
                mt = hooks.merit_of(&ft);
                // a NaN merit fails the comparison
                fnn.is_finite() && mt.is_finite() && mt <= (1.0 - opts.armijo * s) * m0
            } else {
                fnn < fn0
            };
            if fell || h == opts.max_halvings || full_only {
                break fell;
            }
            s *= 0.5;
            h += 1;
        };
        // Armijo's rule refuses a trial that is not finite; the residual rule would take it
        if !armijo && !fnn.is_finite() {
            rep.fnorm.push(fnn);
            rep.stop = Stop::NotFinite;
            rep.non_finite_row = first_non_finite::<P>(&ft);
            return Ok(rep);
        }
        let floor = if s == 1.0 {
            if fell {
                slow::<P>(opts, fn0, fnn, &dz)
            } else {
                (floor_on && fnn > opts.tol).then(|| (fn0 / fnn, max_abs::<P>(&dz)))
            }
        } else {
            None
        };
        if let Some((cut, dzmax)) = floor {
            // old factors are taken as fresh ones once a refused step's retry at this iterate is spent: the floor
            // then ends only a small correction, and a larger one goes on to the damping rule
            let old = !fresh && (fell || !retried);
            if old || dzmax <= opts.floor_dz {
                if fell {
                    rep.scale.push(s);
                    let fprev = fn0;
                    *z = zn;
                    f = ft;
                    fn0 = fnn;
                    m0 = mt;
                    retried = false;
                    let ev = StepEvent {
                        it: rep.scale.len() - 1,
                        fnorm: fprev,
                        fnorm_new: fn0,
                        lam: s,
                        dz: &dz,
                        z,
                        f: &f,
                        fresh,
                    };
                    if !hooks.go_on(ev) {
                        rep.fnorm.push(fn0);
                        rep.stop = Stop::Observer;
                        return Ok(rep);
                    }
                }
                if !fresh && (fell || !retried) {
                    // old factors: the next step forms new ones (one entry of fnorm per step taken); a step left
                    // out is taken again from z, once
                    src.stale();
                    if !fell {
                        rep.fnorm.pop();
                        passes -= 1;
                        retried = true;
                    }
                    continue;
                }
                rep.fnorm.push(fn0);
                rep.stop = Stop::Floor { cut, dz: dzmax };
                return Ok(rep);
            }
        }
        if armijo && !fell {
            if !fresh && !retried {
                // old factors: the step again from z with new ones, once
                src.stale();
                rep.fnorm.pop();
                passes -= 1;
                retried = true;
                continue;
            }
            rep.fnorm.push(fn0);
            rep.stop = Stop::NoDecrease;
            return Ok(rep);
        }
        rep.scale.push(s);
        let fprev = fn0;
        *z = zn;
        f = ft;
        fn0 = fnn;
        m0 = mt;
        retried = false;
        let ev = StepEvent {
            it: rep.scale.len() - 1,
            fnorm: fprev,
            fnorm_new: fn0,
            lam: s,
            dz: &dz,
            z,
            f: &f,
            fresh,
        };
        if !hooks.go_on(ev) {
            rep.fnorm.push(fn0);
            rep.stop = Stop::Observer;
            return Ok(rep);
        }
    }
    rep.fnorm.push(fn0);
    rep.converged = fn0 <= opts.tol;
    rep.stop = if rep.converged { Stop::Tol } else { Stop::MaxIter };
    Ok(rep)
}

/// The trial's own correction (`Damping::Own`): from z with the correction dz, the trials z + lambda dz, lambda = 1,
/// 1/2, ..., 2^-max_halvings, until one has a finite residual, factors the source forms there, and a finite correction
/// smaller than dz in the max norm, or a max |F| at most `tol`. A trial whose residual is not finite, or whose factors
/// fail (a singular or non-finite Jacobian), is refused. The accepted trial's factors and correction are the next
/// step's, so a step costs a residual and a factorization per trial and no other solve. The report's `dz_bar` is
/// each accepted trial's correction max |dz_t| (its error estimate) and `theta` that over max |dz|.
///
/// `tol_dz` (> 0) ends the run converged at an iterate whose correction's max |dz| is at most it ([`Stop::TolDz`]),
/// before any trial: with factors that remove some directions (subspace::Deflated) that is where the rest is solved.
/// The floor rule ([`NewtonOpts::floor_cut`]) ends the run at a full step of max |dz| at most `floor_dz` that cuts max
/// |F| by less than `floor_cut` (the step taken), or that the rule refuses (no halvings follow).
fn newton_own<P: Precision<Native>, Pr: Problem<P> + ?Sized, F: Factored<P>>(
    pr: &Pr,
    z: &mut Vec<Vec<f64>>,
    opts: &NewtonOpts,
    src: &mut impl Source<P, F>,
    proj: Option<Project>,
    hooks: &mut Hooks<P>,
) -> Result<NewtonReport, String> {
    let lam_min = if opts.max_halvings > 1074 {
        0.0
    } else {
        pow2(-(opts.max_halvings as i32))
    };
    let mut rep = NewtonReport::new();
    let mut f = pr.residual(&parts(z), opts.par)?;
    // the factors at z, whether they are fresh, and z's correction, from the trial that reached z
    let mut at_z: Option<(F, bool, Vec<P::Scalar>)> = None;
    while rep.scale.len() < opts.max_iter {
        let fmax = max_abs::<P>(&f);
        rep.fnorm.push(fmax);
        if !fmax.is_finite() {
            rep.stop = Stop::NotFinite;
            rep.non_finite_row = first_non_finite::<P>(&f);
            return Ok(rep);
        }
        if fmax <= opts.tol {
            rep.converged = true;
            rep.stop = Stop::Tol;
            return Ok(rep);
        }
        let (lu, fresh, dz) = match at_z.take() {
            Some(a) => a,
            None => {
                let (lu, fresh) = src.get(&parts(z))?;
                let dz = lu.try_solve_neg(&f)?;
                (lu, fresh, dz)
            }
        };
        let ndz = max_abs::<P>(&dz);
        if opts.tol_dz > 0.0 && ndz <= opts.tol_dz && lu.last_converged() {
            rep.converged = true;
            rep.stop = Stop::TolDz;
            return Ok(rep);
        }
        let mut lam = 1.0;
        let taken = loop {
            if lam < lam_min || lam == 0.0 {
                break None;
            }
            let mut zt = axpy::<P>(&parts(z), &dz, lam);
            if let Some(p) = proj {
                p(&mut zt)?;
            }
            let ft = pr.residual(&parts(&zt), opts.par)?;
            let nft = max_abs::<P>(&ft);
            // a failed factorization or solve at the trial refuses it
            let own = if nft.is_finite() {
                src.get(&parts(&zt))
                    .and_then(|(lu, fr)| lu.try_solve_neg(&ft).map(|d| (lu, fr, d)))
                    .ok()
            } else {
                None
            };
            if let Some((lu, fr, dzt)) = own {
                let ndt = max_abs::<P>(&dzt);
                if ndt.is_finite() && (ndt < ndz || nft <= opts.tol) {
                    break Some((zt, ft, nft, lu, fr, dzt, ndt));
                }
            }
            if lam == 1.0 && opts.floor_cut > 0.0 && ndz <= opts.floor_dz {
                rep.fnorm.push(fmax);
                rep.stop = Stop::Floor {
                    cut: fmax / nft,
                    dz: ndz,
                };
                return Ok(rep);
            }
            lam *= 0.5;
        };
        let Some((zt, ft, nft, lu, fr, dzt, ndt)) = taken else {
            rep.fnorm.push(fmax);
            rep.stop = Stop::Refused;
            return Ok(rep);
        };
        rep.theta_full.push(if lam == 1.0 {
            ndt / ndz
        } else {
            let rest = P::from_dd(DD::from_f64(1.0 - lam));
            let d: Vec<P::Scalar> = dzt.iter().zip(&dz).map(|(&b, &d)| b - d * rest).collect();
            max_abs::<P>(&d) / ndz / (lam * (2.0 - lam))
        });
        rep.scale.push(lam);
        rep.theta.push(ndt / ndz);
        rep.dz_bar.push(ndt);
        *z = zt;
        f = ft;
        at_z = Some((lu, fr, dzt));
        let ev = StepEvent {
            it: rep.scale.len() - 1,
            fnorm: fmax,
            fnorm_new: nft,
            lam,
            dz: &dz,
            z,
            f: &f,
            fresh,
        };
        if !hooks.go_on(ev) {
            rep.fnorm.push(nft);
            rep.stop = Stop::Observer;
            return Ok(rep);
        }
        if lam == 1.0 {
            if let Some((cut, d)) = slow::<P>(opts, fmax, nft, &dz) {
                if d <= opts.floor_dz {
                    rep.fnorm.push(nft);
                    rep.stop = Stop::Floor { cut, dz: d };
                    return Ok(rep);
                }
            }
        }
    }
    let fmax = max_abs::<P>(&f);
    rep.fnorm.push(fmax);
    rep.converged = fmax <= opts.tol;
    rep.stop = if rep.converged { Stop::Tol } else { Stop::MaxIter };
    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Double, DD};

    /// Reusing the buffer must preserve the full correction before rounding, even when
    /// the high parts cancel. Subtracting just the high parts must lose that correction.
    #[test]
    fn correction_norm_keeps_cancellation() {
        let mut work = vec![f64::NAN; 16];
        let a = [DD::new(1.0, 1e-18), DD::new(2.0, -3e-18)];
        let b = [DD::ONE, DD::from_f64(2.0)];
        let weights = [0.25, 2.0];
        for w in [Some(weights.as_slice()), None] {
            let terms = a.iter().zip(b).map(|(&x, y)| x - y);
            let got = norm_terms::<Double>(terms, w, &mut work);
            let want = match w {
                Some(_) => 4e-18 * ((1.0 + (1.5e-18_f64 / 4e-18).powi(2)) / 2.0).sqrt(),
                None => norm2::<Double>(&[a[0] - b[0], a[1] - b[1]]),
            };
            assert_eq!(got.to_bits(), want.to_bits());
            let wrong = a.iter().zip(b).map(|(&x, y)| DD::from_f64(x.hi - y.hi));
            assert_ne!(norm_terms::<Double>(wrong, w, &mut work), want);
        }
    }

    /// The norm of two entries of 1e160 is 1.414e160, finite. The control is the unscaled sum of squares, which
    /// overflows to infinity, so the scaling is what the check sees.
    #[test]
    fn norm2_does_not_overflow() {
        let v = [DD::from_f64(1e160), DD::from_f64(1e160)];
        let n = norm2::<Double>(&v);
        assert!((n / (1e160 * 2f64.sqrt()) - 1.0).abs() < 1e-15, "norm {n}");
        let naive = v.iter().map(|x| x.hi * x.hi).sum::<f64>().sqrt();
        assert!(naive.is_infinite());
    }

    /// A NaN entry makes the norm NaN, and zeros give zero.
    #[test]
    fn norm2_nan_and_zero() {
        assert!(norm2::<Double>(&[DD::from_f64(1.0), DD::from_f64(f64::NAN)]).is_nan());
        assert_eq!(norm2::<Double>(&[DD::ZERO, DD::ZERO]), 0.0);
    }
}
