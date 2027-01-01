//! Whether a solve has fixed the number it was made for: the same number must come back from starts moved to both sides
//! of it, and on a finer grid.
//!
//! A small residual does not show this. Where the equations barely see a direction of the unknowns, every point along
//! it solves them to rounding, and the solve ends near wherever it began ([`crate::subspace`] finds such directions).
//! Nor does one grid show its own error. [`confirm`] makes three solves of the caller's
//! [`Resolve`]: two on its grid, from the number moved up and down, and one on a finer grid from an answer of these, moved
//! again. They are accepted only if all three end and agree.
//!
//! What it cannot see is an error that all three share, such as one in the equations.
use multidouble::dd::DD;

/// A solve that can be made again from another start and on a finer grid
pub trait Resolve {
    type State;
    /// the number that the solve is made for
    fn number(&self, at: &Self::State) -> DD;
    /// the same state with the number set to `to`, as a start
    fn moved(&self, at: &Self::State, to: DD) -> Self::State;
    /// Solve from a start, on the grid itself or on a finer one, whose tolerances should be tighter too. An error is
    /// the reason why the solve did not converge. The start may be a solution of the coarser grid.
    fn solve(&mut self, start: &Self::State, finer: bool) -> Result<Self::State, String>;
}

/// The settings of [`confirm`]
#[derive(Clone, Copy, Debug)]
pub struct ConfirmOpts {
    /// how far the starts are moved, relative to the number (default 1e-3)
    pub push: f64,
    /// The largest difference accepted between two of the answers, relative to the number (default 1e-6). At most a
    /// tenth of `push`, since a solve that returns its start would pass a wider one.
    pub tol: f64,
    /// the size that both are relative to where the number is smaller than it (default 0)
    pub scale: f64,
}

impl Default for ConfirmOpts {
    fn default() -> Self {
        ConfirmOpts {
            push: 1e-3,
            tol: 1e-6,
            scale: 0.0,
        }
    }
}

/// One of the solves
#[derive(Clone, Debug)]
pub struct Trial {
    pub finer: bool,
    /// the number that it started from
    pub start: DD,
    /// the number that it returned, or why it has none
    pub end: Result<DD, String>,
}

/// What the solves of [`confirm`] found
#[derive(Clone, Debug)]
pub struct Confirmation<S> {
    /// whether all three ended and agree to the tolerance
    pub accepted: bool,
    /// from above and from below on the grid itself, then on the finer grid
    pub trials: Vec<Trial>,
    /// The difference of the two answers on one grid, infinite where one is missing. A start that is still seen in the
    /// answer shows here: the equations do not fix the number, or the solve ended too early.
    pub by_start: f64,
    /// the largest difference of the finer grid's answer from the others, infinite where one is missing: the grid's
    /// error
    pub by_grid: f64,
    /// the finer grid's solution
    pub state: Option<S>,
}

impl<S> Confirmation<S> {
    /// the largest difference between two of the answers, which bounds no error but measures it
    pub fn spread(&self) -> f64 {
        self.by_start.max(self.by_grid)
    }
}

/// Solve three times from starts moved away from `at`, a solution or a guess, and compare the numbers that come back.
/// An error where the test could not fail: the settings let a start pass for an answer, or [`Resolve::moved`] did not
/// move the number.
pub fn confirm<R: Resolve>(r: &mut R, at: &R::State, opts: &ConfirmOpts) -> Result<Confirmation<R::State>, String> {
    let ConfirmOpts { push, tol, scale } = *opts;
    if !(push > 0.0 && push < 1.0 && tol > 0.0 && tol <= 0.1 * push) {
        return Err(format!(
            "confirm: tol {tol:e} must be positive and at most a tenth of push {push:e}, below 1"
        ));
    }
    let size = r.number(at).hi.abs().max(scale);
    if !(size > 0.0 && size.is_finite()) {
        return Err("confirm: the number is zero or not finite, and no scale is given".into());
    }
    let start = |r: &R, at: &R::State, by: f64| {
        let old = r.number(at);
        let to = old + DD::from_f64(by * size);
        let s = r.moved(at, to);
        let new = r.number(&s);
        if (new - to).hi.abs() <= 1e-3 * push * size && (new - old).hi != 0.0 {
            Ok((s, to))
        } else {
            Err(format!(
                "confirm: a start moved to {:e} has the number {:e}",
                to.hi, new.hi
            ))
        }
    };
    let mut trials = Vec::with_capacity(3);
    let mut run = |r: &mut R, (from, start): (R::State, DD), finer: bool| {
        let end = r.solve(&from, finer);
        let number = end.as_ref().map(|e| r.number(e)).map_err(String::clone);
        let found = number.as_ref().is_ok_and(|x| x.hi.is_finite());
        trials.push(Trial {
            finer,
            start,
            end: number,
        });
        end.ok().filter(|_| found)
    };
    let mut first = None;
    for by in [push, -push] {
        let s = start(r, at, by)?;
        first = run(r, s, false).or(first);
    }
    let s = start(r, first.as_ref().unwrap_or(at), push)?;
    let state = run(r, s, true);
    let apart = |i: usize, j: usize| match (&trials[i].end, &trials[j].end) {
        // the difference of two finite numbers can overflow
        (Ok(a), Ok(b)) => Some((*a - *b).hi.abs())
            .filter(|d| d.is_finite())
            .unwrap_or(f64::INFINITY),
        _ => f64::INFINITY,
    };
    let (by_start, by_grid) = (apart(0, 1), apart(2, 0).max(apart(2, 1)));
    Ok(Confirmation {
        accepted: by_start.max(by_grid) <= tol * size,
        by_start,
        by_grid,
        state,
        trials,
    })
}
