//! Newton's method through a ladder of precisions: each stage runs the damped loop of [`crate::newton`] with its
//! residual, its Jacobian and its factors in precisions of its own, and ends at its floor by the floor rule
//! ([`NewtonOpts::floor_cut`]). The next stage then continues from that state in a higher precision.
//!
//! A residual in double-double has a floor of about 2^-106 of its terms, so a tolerance below it is not a stop rule:
//! the floor rule ends the stage at the first full step of max |dz| at most `floor_dz` that cuts max |F| by less than
//! `floor_cut` (10), whether the damping takes it or refuses it. A stage also ends at its own `max_iter` and at a
//! refused step. Two ladders are typical:
//!
//! * the residuals': double-double, quad-double and octo-double residuals with one Jacobian and solve, the later
//!   stages taking chord steps with the last factors formed;
//! * the Jacobians': with the residual in P, a Jacobian formed in double-double, then in quad-double with
//!   double-double factors, then in quad-double with quad-double factors (multidouble's `QDLu`), whose steps contract
//!   by cond(J) 2^-209 where the double-double factors' contract by cond(J) 2^-104.
//!
//! A chord stage ([`Stage::chord`]) takes its steps with the factors in hand, from this stage or an earlier one. A
//! chord step that cuts max |F| by less than `floor_cut`, or that the damping refuses, has new factors formed for the
//! next step instead of ending the stage. Only a step with factors formed at its own iterate stops a stage at the
//! floor.
//!
//! [`newton_ladder_with`] adds the caller's factors for any stage, in place of the ones the stage forms (factors with
//! some directions removed, factors kept by the caller's own solver), and an observer of every step, whose false ends
//! the stage it is in, so that the next stage continues from there (a phase switched by a stall test of the caller's).
use crate::newton::{
    check_opts, damped, Factored, FactorsIn, Hooks, Lower, Lowered, NewtonOpts, NewtonReport, Source, StepEvent, Stop,
};
use crate::prec::max_abs;
use crate::Problem;
use multidouble::precision::{Double, Octo, Precision, Quad};
use multidouble::simd::Native;
use std::rc::Rc;

/// The precision of a stage's residual or Jacobian
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prec {
    Double,
    Quad,
    Octo,
}

impl Prec {
    /// the number of f64 parts of a scalar
    pub fn parts(self) -> usize {
        match self {
            Prec::Double => 2,
            Prec::Quad => 4,
            Prec::Octo => 8,
        }
    }
}

/// The precision a stage's factors solve in
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solve {
    /// the f64 LU of the Jacobian's leading parts ([`Lower::F64`])
    F64,
    /// the double-double LU ([`Lower::Double`])
    Double,
    /// the quad-double LU (`QDLu`, [`FactorsIn`])
    Quad,
    /// the octo-double LU (`ODLu`, [`FactorsIn`])
    Octo,
}

/// One stage of [`newton_ladder`]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stage {
    /// the residual's precision, and the state's
    pub res: Prec,
    /// the precision the Jacobian is formed in, at the state's leading parts
    pub jac: Prec,
    /// the precision its factors solve in
    pub solve: Solve,
    /// Newton steps at most in the stage
    pub max_iter: usize,
    /// chord steps with the factors in hand (the module's documentation)
    pub chord: bool,
}

impl Stage {
    /// a stage that forms its factors at every step
    pub fn new(res: Prec, jac: Prec, solve: Solve, max_iter: usize) -> Stage {
        Stage {
            res,
            jac,
            solve,
            max_iter,
            chord: false,
        }
    }

    /// the stage with chord steps
    pub fn with_chord(self) -> Stage {
        Stage { chord: true, ..self }
    }
}

/// The residuals' ladder: double-double, quad-double and octo-double residuals, the Jacobian formed in `jac` and
/// solved in `solve`; the first stage takes up to `max_iter` steps, each later one up to `max_hi`, as chord steps
pub fn residual_ladder(jac: Prec, solve: Solve, max_iter: usize, max_hi: usize) -> Vec<Stage> {
    vec![
        Stage::new(Prec::Double, jac, solve, max_iter),
        Stage::new(Prec::Quad, jac, solve, max_hi).with_chord(),
        Stage::new(Prec::Octo, jac, solve, max_hi).with_chord(),
    ]
}

/// The Jacobians' ladder at the residual `res`: the Jacobian formed in double-double and solved there, then formed in
/// quad-double and solved in double-double, then formed and solved in quad-double; `max_iter` steps each
pub fn jacobian_ladder(res: Prec, max_iter: usize) -> Vec<Stage> {
    vec![
        Stage::new(res, Prec::Double, Solve::Double, max_iter),
        Stage::new(res, Prec::Quad, Solve::Double, max_iter),
        Stage::new(res, Prec::Quad, Solve::Quad, max_iter),
    ]
}

/// What [`newton_ladder`] did: each stage run with its report, whose `stop` says why it ended (with `non_finite_row`
/// the row of a residual that is not finite) and whose last `fnorm` is the floor or the tolerance it reached; the
/// Jacobians formed; and whether the last stage converged
#[derive(Clone, Debug)]
pub struct LadderReport {
    pub stages: Vec<(Stage, NewtonReport)>,
    pub jacobians: usize,
    pub converged: bool,
}

/// the factors of one stage: its own, or the caller's (`newton_ladder_with`)
enum Lu<C> {
    Low(Lowered),
    Quad(FactorsIn<Quad>),
    // boxed, as an octo-double LU (multidouble's ODMixedLu) is several times the others' size
    Octo(Box<FactorsIn<Octo>>),
    Caller(C),
}

impl<P: Precision<Native>, C: Factored<P>> Factored<P> for Lu<C> {
    fn solve_neg(&self, r: &[P::Scalar]) -> Vec<P::Scalar> {
        match self {
            Lu::Low(l) => Factored::<P>::solve_neg(l, r),
            Lu::Quad(f) => Factored::<P>::solve_neg(f, r),
            Lu::Octo(f) => Factored::<P>::solve_neg(&**f, r),
            Lu::Caller(c) => c.solve_neg(r),
        }
    }
    fn try_solve_neg(&self, r: &[P::Scalar]) -> Result<Vec<P::Scalar>, String> {
        match self {
            Lu::Caller(c) => c.try_solve_neg(r),
            _ => Ok(Factored::<P>::solve_neg(self, r)),
        }
    }
    fn last_converged(&self) -> bool {
        match self {
            Lu::Caller(c) => c.last_converged(),
            _ => true,
        }
    }
}

/// The factors of no caller: [`newton_ladder`]'s, which has none to give
pub enum NoFactors {}

impl<P: Precision<Native>> Factored<P> for NoFactors {
    fn solve_neg(&self, _: &[P::Scalar]) -> Vec<P::Scalar> {
        match *self {}
    }
}

/// A step a stage of [`newton_ladder_with`] took, as the caller's observer sees it
pub struct LadderStep<'a> {
    /// the stage's index in the ladder's stages
    pub stage: usize,
    /// the step's index among those the stage took, from 0
    pub it: usize,
    /// max |F| at the iterate the step left
    pub fnorm: f64,
    /// max |F| at the iterate it reached
    pub fnorm_new: f64,
    /// lambda: the step was lambda dz
    pub lam: f64,
    /// max |dz| of the full correction dz (its leading parts)
    pub dz: f64,
    /// the iterate reached, the stage's parts
    pub z: &'a [Vec<f64>],
    /// whether the step's factors were formed at the iterate it left
    pub fresh: bool,
}

/// The caller's factors of stage s at z ([`LadderHooks::factors`]): Some((factors, fresh)) to take them, None for the
/// stage's own
pub type StageFactors<'a, C> = &'a mut dyn FnMut(usize, &[&[f64]]) -> Result<Option<(C, bool)>, String>;

/// The caller's observer of a ladder's steps ([`LadderHooks::observe`]): true to go on
pub type LadderObserve<'a> = &'a mut dyn FnMut(&LadderStep) -> bool;

/// What the caller adds to [`newton_ladder_with`]; the default adds nothing
pub struct LadderHooks<'a, C> {
    /// the caller's factors for stage s (its index) at z, with whether they were formed there, or None for the
    /// factors the stage forms itself; asked wherever the stage would form its own, so a chord stage keeps them as it
    /// keeps its own
    pub factors: Option<StageFactors<'a, C>>,
    /// called after each step taken; false ends the stage there ([`Stop::Observer`]), and the next stage continues
    /// from its iterate
    pub observe: Option<LadderObserve<'a>>,
}

impl<C> Default for LadderHooks<'_, C> {
    fn default() -> Self {
        LadderHooks {
            factors: None,
            observe: None,
        }
    }
}

/// the leading k parts of z, zero parts added past its own
fn lead(z: &[&[f64]], k: usize) -> Vec<Vec<f64>> {
    let n = z[0].len();
    (0..k)
        .map(|q| z.get(q).map_or_else(|| vec![0.0; n], |p| p.to_vec()))
        .collect()
}

/// The factors of a stage: formed at the step's iterate, or with `chord` the ones in hand until they go stale; the
/// caller's where it gives them (stage `index`)
struct Kept<'a, 'h, Pr: ?Sized, C> {
    pr: &'a Pr,
    st: Stage,
    index: usize,
    par: bool,
    kept: &'a mut Option<Rc<Lu<C>>>,
    stale: bool,
    formed: usize,
    caller: Option<&'a mut StageFactors<'h, C>>,
}

impl<Pr, C> Kept<'_, '_, Pr, C>
where
    Pr: Problem<Double> + Problem<Quad> + Problem<Octo> + ?Sized,
{
    /// the caller's factors at z and whether they are fresh, or the Jacobian at z in the stage's precision, factored
    /// in its solve's
    fn form(&mut self, z: &[&[f64]]) -> Result<(Lu<C>, bool), String> {
        if let Some(f) = self.caller.as_mut() {
            if let Some((c, fresh)) = f(self.index, z)? {
                return Ok((Lu::Caller(c), fresh));
            }
        }
        let zj = lead(z, self.st.jac.parts());
        let zj: Vec<&[f64]> = zj.iter().map(Vec::as_slice).collect();
        let (c, ld) = match self.st.jac {
            Prec::Double => Problem::<Double>::jacobian(self.pr, &zj, self.par)?,
            Prec::Quad => Problem::<Quad>::jacobian(self.pr, &zj, self.par)?,
            Prec::Octo => Problem::<Octo>::jacobian(self.pr, &zj, self.par)?,
        };
        let n = Problem::<Double>::len(self.pr);
        let lu = match self.st.solve {
            Solve::F64 => Lu::Low(Lowered::factor(n, ld, c, Lower::F64, self.par)?),
            Solve::Double => Lu::Low(Lowered::factor(n, ld, c, Lower::Double, self.par)?),
            Solve::Quad => Lu::Quad(FactorsIn::factor(n, ld, c, self.par)?),
            Solve::Octo => Lu::Octo(Box::new(FactorsIn::factor(n, ld, c, self.par)?)),
        };
        Ok((lu, true))
    }
}

impl<P: Precision<Native>, Pr, C: Factored<P>> Source<P, Rc<Lu<C>>> for Kept<'_, '_, Pr, C>
where
    Pr: Problem<Double> + Problem<Quad> + Problem<Octo> + ?Sized,
{
    fn get(&mut self, z: &[&[f64]]) -> Result<(Rc<Lu<C>>, bool), String> {
        if self.st.chord && !self.stale {
            if let Some(f) = self.kept.as_ref() {
                return Ok((f.clone(), false));
            }
        }
        let (lu, fresh) = self.form(z)?;
        let f = Rc::new(lu);
        *self.kept = Some(f.clone());
        self.stale = false;
        self.formed += 1;
        Ok((f, fresh))
    }
    fn stale(&mut self) {
        // the factors in hand are dropped, so that a later stage forms its own too
        self.stale = true;
        *self.kept = None;
    }
}

/// One stage's damped loop in P, the caller's observer (if any) told of each step as a [`LadderStep`]
fn stage<P: Precision<Native>, Pr, C: Factored<P>>(
    pr: &Pr,
    z: &mut Vec<Vec<f64>>,
    o: &NewtonOpts,
    src: &mut Kept<'_, '_, Pr, C>,
    index: usize,
    watch: Option<&mut LadderObserve<'_>>,
) -> Result<NewtonReport, String>
where
    Pr: Problem<P> + Problem<Double> + Problem<Quad> + Problem<Octo> + ?Sized,
{
    let Some(w) = watch else {
        return damped::<P, Pr, Rc<Lu<C>>>(pr, z, o, src, None, &mut Hooks::default());
    };
    let mut obs = |ev: &StepEvent<P>| {
        w(&LadderStep {
            stage: index,
            it: ev.it,
            fnorm: ev.fnorm,
            fnorm_new: ev.fnorm_new,
            lam: ev.lam,
            dz: max_abs::<P>(ev.dz),
            z: ev.z,
            fresh: ev.fresh,
        })
    };
    let mut hooks = Hooks {
        merit: None,
        observe: Some(&mut obs),
    };
    damped::<P, Pr, Rc<Lu<C>>>(pr, z, o, src, None, &mut hooks)
}

/// z with k parts: zero parts added, or the leading k kept (the state rounded to the stage's precision)
fn resize(z: &mut Vec<Vec<f64>>, k: usize) {
    let n = z[0].len();
    z.truncate(k);
    z.resize(k, vec![0.0; n]);
}

/// Newton's method from z (any number of part arrays, updated in place and left with the last stage's parts) through
/// `stages` in turn, each the damped loop of `opts` (its `max_iter` replaced by the stage's) in the stage's
/// precisions, until one converges to `opts.tol` (or `opts.tol_dz`). A stage that ends otherwise hands its state to
/// the next, except one whose residual is not finite, which ends the ladder. With `opts.floor_cut` 0 the stages end
/// only at their step caps and refusals.
pub fn newton_ladder<Pr>(
    pr: &Pr,
    z: &mut Vec<Vec<f64>>,
    stages: &[Stage],
    opts: &NewtonOpts,
) -> Result<LadderReport, String>
where
    Pr: Problem<Double> + Problem<Quad> + Problem<Octo> + ?Sized,
{
    newton_ladder_with::<Pr, NoFactors>(pr, z, stages, opts, LadderHooks::default())
}

/// `newton_ladder` with the caller's hooks ([`LadderHooks`]): its factors for any stage, which `factors` gives where
/// the stage would form its own (a stage it gives None takes its own Jacobian and solve), and its observer of every
/// step, whose false ends the stage it is in. A stage the observer ends hands its state to the next, as any stage
/// that does not converge. With no hooks it is `newton_ladder`, bit for bit, and with the caller's factors equal to
/// the stage's own, likewise.
pub fn newton_ladder_with<Pr, C>(
    pr: &Pr,
    z: &mut Vec<Vec<f64>>,
    stages: &[Stage],
    opts: &NewtonOpts,
    mut hooks: LadderHooks<C>,
) -> Result<LadderReport, String>
where
    Pr: Problem<Double> + Problem<Quad> + Problem<Octo> + ?Sized,
    C: Factored<Double> + Factored<Quad> + Factored<Octo>,
{
    check_opts(opts)?;
    if stages.is_empty() || z.is_empty() {
        return Err("newton_ladder: no stages or no state".into());
    }
    let mut kept: Option<Rc<Lu<C>>> = None;
    let mut out = LadderReport {
        stages: Vec::new(),
        jacobians: 0,
        converged: false,
    };
    for (index, &st) in stages.iter().enumerate() {
        resize(z, st.res.parts());
        let o = NewtonOpts {
            max_iter: st.max_iter,
            ..*opts
        };
        let mut src = Kept {
            pr,
            st,
            index,
            par: opts.par,
            kept: &mut kept,
            stale: false,
            formed: 0,
            caller: hooks.factors.as_mut(),
        };
        let watch = hooks.observe.as_mut();
        let rep = match st.res {
            Prec::Double => stage::<Double, Pr, C>(pr, z, &o, &mut src, index, watch)?,
            Prec::Quad => stage::<Quad, Pr, C>(pr, z, &o, &mut src, index, watch)?,
            Prec::Octo => stage::<Octo, Pr, C>(pr, z, &o, &mut src, index, watch)?,
        };
        out.jacobians += src.formed;
        let (done, stop) = (rep.converged, rep.stop);
        out.stages.push((st, rep));
        if done || stop == Stop::NotFinite {
            out.converged = done;
            break;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// x^2 = 2 in any precision, counting its Jacobians
    struct Sqrt2(Cell<usize>);

    impl<P: Precision<Native>> Problem<P> for Sqrt2 {
        fn len(&self) -> usize {
            1
        }
        fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<P::Scalar>, String> {
            let x = P::from_raw(&z.iter().map(|p| p[0]).collect::<Vec<_>>());
            Ok(vec![x * x - P::from_dd(multidouble::dd::DD::from_f64(2.0))])
        }
        fn jacobian(&self, z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
            self.0.set(self.0.get() + 1);
            let x = P::from_raw(&z.iter().map(|p| p[0]).collect::<Vec<_>>());
            let d = x + x;
            let ld = multidouble::linalg::ld_for(1);
            Ok((
                (0..P::PARTS)
                    .map(|q| {
                        let mut c = vec![0.0; ld];
                        c[0] = P::part(d, q);
                        c
                    })
                    .collect(),
                ld,
            ))
        }
    }

    /// Pass: once a chord stage marks its factors stale, the next stage's first step forms new ones rather than take
    /// the stale ones from the cache the stages share (the factors formed count 1, and the cache holds them).
    #[test]
    fn stale_factors_are_not_handed_on() {
        let pr = Sqrt2(Cell::new(0));
        let st = Stage::new(Prec::Double, Prec::Double, Solve::Double, 4).with_chord();
        let z = [vec![1.5], vec![0.0]];
        let zr: Vec<&[f64]> = z.iter().map(Vec::as_slice).collect();
        let mut kept = None;
        let mut first = Kept::<_, NoFactors> {
            pr: &pr,
            st,
            index: 0,
            par: false,
            kept: &mut kept,
            stale: false,
            formed: 0,
            caller: None,
        };
        let _ = Source::<Double, Rc<Lu<NoFactors>>>::get(&mut first, &zr).unwrap();
        Source::<Double, Rc<Lu<NoFactors>>>::stale(&mut first);
        let mut next = Kept::<_, NoFactors> {
            pr: &pr,
            st,
            index: 1,
            par: false,
            kept: &mut kept,
            stale: false,
            formed: 0,
            caller: None,
        };
        let (_, fresh) = Source::<Double, Rc<Lu<NoFactors>>>::get(&mut next, &zr).unwrap();
        assert!(
            fresh && next.formed == 1 && pr.0.get() == 2,
            "the stale factors were handed on"
        );
        assert!(kept.is_some());
    }
}
