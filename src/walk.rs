//! Natural continuation of a branch F(z, p) = 0 in its parameter: each step predicts z at the next p by the Lagrange
//! polynomial through the last solved points ([`crate::predict::lagrange_dd`]), hands the prediction to the caller's
//! solve, asks the caller's check whether to take the solution, and sets the next step's length.
//!
//! The caller implements [`Walk`]: the solve, the check, which can also move the walk to a finer grid and have the
//! same p solved again there, and the hook that saves a point taken and may change the grid for the next one. The
//! history's states all lie on one grid, so a change of grid moves every one of them.
//!
//! Every step is a whole multiple of `step_min`, so that with a power of two the parameters stay short numbers.
//! [`Walk::land`] may move a step's end a little, to a double or a short decimal.
//!
//! The error of the polynomial through p_1, ..., p_n at p is C prod_i (p - p_i), with C the branch's n-th divided
//! difference, about its n-th derivative over n!. Newton's first contraction theta_0 grows as that error, so it is a
//! constant times the same product, and one solve gives the constant at the order and the spacings its prediction was
//! made with. The next step h is the longest with prod_i (h + d_i) at most the last product over r = theta_0 /
//! `theta_target`, d_i the distances to the last n points, so that unequal steps and widely spaced first states count as
//! they are. The number of Newton steps to a tolerance grows only as log log(1 / theta_0), so the longest step whose
//! contraction is safe costs the least per unit of p, however large its prediction's error. For a solve that tells no
//! contraction, `err_target` bounds the error itself: r is then the larger of the two ratios. A step is within a factor
//! two of the last and is not longer after a refusal. While the history is still shorter than `order` it is not
//! shorter either, since the next prediction goes through one more point.
//!
//! A step is refused when the solve fails, when its solution is not finite, or when the check refuses it. The step is
//! then halved from the same history. A refused step of one `step_min` ends the walk ([`End::StepTooSmall`]), with the
//! place and the last refusal's reason. A fold ends it so, where no solution lies ahead and dz/dp grows without bound;
//! [`crate::arclength`] passes one.
//!
//! The walk's state is the history and the next step ([`Taken::next`]) alone, so that a walk started from the last
//! `order` points and that step takes the points an unbroken one takes, bit for bit.
use crate::prec::{nan_max, parts};
use crate::predict::lagrange_dd;
use crate::real::pow2;
use multidouble::dd::DD;
use multidouble::precision::Precision;
use multidouble::simd::Native;
use std::fmt;

/// A solved point of the branch: the parameter p and the state z (P::PARTS part arrays)
#[derive(Clone, Debug)]
pub struct Point {
    pub p: DD,
    pub z: Vec<Vec<f64>>,
}

/// What [`Walk::check`] says of a solved point
#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    /// the point is good
    Take,
    /// the point is not good, for this reason: a shorter step from the same history
    Refuse(String),
    /// The check moved the history and the point to another grid: solve again at the same p, from the moved point.
    /// Return it only after a move, with [`Verdict::Stop`] where there is no further grid.
    Again,
    /// the walk ends here for this reason, without the point
    Stop(String),
}

/// One point taken
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Taken {
    pub p: DD,
    /// the step's length |p - p_last|
    pub step: f64,
    /// the points the prediction went through
    pub points: usize,
    /// the distance of the solution from its prediction ([`Walk::distance`]), on the grid of the first solve at p
    pub err: f64,
    /// Newton's first contraction in the first solve at p, as [`Walk::solve`] gave it
    pub theta: f64,
    /// the refused steps before it, from the same history
    pub refused: usize,
    /// the next step's length: a walk resumed from this point starts with it ([`WalkOpts::step`])
    pub next: f64,
}

/// One step refused: the parameter tried, the step's length and the reason
#[derive(Clone, Debug, PartialEq)]
pub struct Refusal {
    pub p: DD,
    pub step: f64,
    pub why: String,
}

/// Why the walk ended
#[derive(Clone, Debug, PartialEq)]
pub enum End {
    /// the last point is at the parameter asked for
    Reached,
    /// a step of one `step_min` from the last point p was refused, for this reason
    StepTooSmall { p: DD, step_min: f64, why: String },
    /// the check, or the hook after a point, ended it at the parameter p
    Stopped { p: DD, why: String },
}

impl fmt::Display for End {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            End::Reached => write!(f, "reached"),
            End::StepTooSmall { p, step_min, why } => {
                write!(
                    f,
                    "stopped at p = {}: a step of {step_min} from it was refused: {why}",
                    p.hi
                )
            }
            End::Stopped { p, why } => write!(f, "stopped at p = {}: {why}", p.hi),
        }
    }
}

/// What [`walk`] did: the points taken, the steps refused, and why it ended
#[derive(Clone, Debug)]
pub struct Report {
    pub taken: Vec<Taken>,
    pub refused: Vec<Refusal>,
    pub end: End,
}

impl Report {
    /// whether the walk reached the parameter asked for
    pub fn reached(&self) -> bool {
        self.end == End::Reached
    }
}

/// The caller's side of [`walk`]
pub trait Walk<P: Precision<Native>> {
    /// Solves F(z, p) = 0 from the prediction z, which the solution replaces. Returns Newton's first contraction
    /// theta_0 ([`crate::NewtonReport::theta`]), or 0 where there is none to tell; one that is
    /// not finite refuses the step. An error, such as a Newton loop that did not converge or a residual that cannot be
    /// formed at the prediction, refuses the step with that reason.
    fn solve(&mut self, p: DD, z: &mut Vec<Vec<f64>>) -> Result<f64, String>;

    /// Where a step that would end at p ends instead: a parameter near p that is a short number, such as the double of a
    /// decimal. p itself by default. The step to the walk's end is not asked. One that does not lie between the last
    /// point and the end of the walk is an error.
    fn land(&self, p: DD) -> DD {
        p
    }

    /// Whether to take the solved point `new`, at the distance `err` from its prediction. With [`Verdict::Again`] this
    /// call has moved `new` and every state of `hist` to another grid. An error ends the walk with that error.
    fn check(&mut self, hist: &mut [Point], new: &mut Point, err: f64) -> Result<Verdict, String>;

    /// Called after each point taken, the last of `hist`: the place to save it with `at.next`, and to move every state
    /// of `hist` to another grid for the next step. A resumed walk repeats this one only if what was saved is `hist` as
    /// this call leaves it. False ends the walk. An error ends it with that error.
    fn taken(&mut self, hist: &mut [Point], at: &Taken) -> Result<bool, String> {
        let _ = (hist, at);
        Ok(true)
    }

    /// The distance of a solution from its prediction that the step control reads: by default max |z_i - pred_i|
    fn distance(&self, pred: &[Vec<f64>], z: &[Vec<f64>]) -> f64 {
        let (mut a, mut b) = (vec![0.0; P::PARTS], vec![0.0; P::PARTS]);
        (0..z[0].len())
            .map(|i| {
                for q in 0..P::PARTS {
                    (a[q], b[q]) = (z[q][i], pred[q][i]);
                }
                P::to_dd(P::from_raw(&a) - P::from_raw(&b)).hi.abs()
            })
            .fold(0.0, nan_max)
    }
}

/// The settings of [`walk`]
#[derive(Clone, Copy, Debug)]
pub struct WalkOpts {
    /// the points the predictor goes through at most, and the history kept
    pub order: usize,
    /// the first step's length; a resumed walk's is the last point's [`Taken::next`]
    pub step: f64,
    /// the smallest step, of which every step is a whole multiple (the last one, to `to`, need not be), before
    /// [`Walk::land`]
    pub step_min: f64,
    pub step_max: f64,
    /// Newton's first contraction theta_0 the step aims at
    pub theta_target: f64,
    /// a distance of the solution from its prediction the step stays below, for a solve that tells no contraction or
    /// where a far prediction could reach another branch (infinite, the default: no bound)
    pub err_target: f64,
}

impl Default for WalkOpts {
    fn default() -> Self {
        WalkOpts {
            order: 4,
            step: 0.0625,
            step_min: 1.0 / 4096.0,
            step_max: 1.0,
            theta_target: 0.125,
            err_target: f64::INFINITY,
        }
    }
}

/// solves at one p at most, before the check must have said something other than `Again`
const MAX_AGAIN: usize = 16;

/// The most steps of `unit`, from `lo` to `hi`, whose product prod_i (h + d_i) is at most `bound`; `lo` where none is
fn longest(d: &[f64], unit: f64, bound: f64, mut lo: u64, mut hi: u64) -> u64 {
    let fits = |k: u64| d.iter().map(|&x| k as f64 * unit + x).product::<f64>() <= bound;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// The states' shape: P::PARTS part arrays of one length, the same for all
fn check_states<P: Precision<Native>>(hist: &[Point]) -> Result<(), String> {
    let n = hist[0].z.first().map_or(0, |q| q.len());
    let ok = |pt: &Point| pt.z.len() == P::PARTS && pt.z.iter().all(|q| q.len() == n);
    match hist.iter().find(|pt| !ok(pt)) {
        None => Ok(()),
        Some(pt) => Err(format!(
            "walk: the state at p = {} has {} parts of lengths {:?}, not {} of {n}: a change of grid moves every state",
            pt.p.hi,
            pt.z.len(),
            pt.z.iter().map(|q| q.len()).collect::<Vec<_>>(),
            P::PARTS
        )),
    }
}

/// Continues the branch from the last point of `hist` to the parameter `to`, by the module's rules. `hist` holds one
/// solved point or more, in the order of travel and on one grid; it is left with the last `order` points. A step that
/// cannot be taken is no error: the report's `end` tells how far the walk came and why ([`Report::reached`]). Errors
/// are the settings', the states' shape, and those of `check` and `taken`.
pub fn walk<P: Precision<Native>, W: Walk<P> + ?Sized>(
    w: &mut W,
    hist: &mut Vec<Point>,
    to: DD,
    opts: &WalkOpts,
) -> Result<Report, String> {
    let WalkOpts {
        order,
        step,
        step_min: unit,
        step_max,
        ..
    } = *opts;
    // NaN fails each comparison
    let lengths = unit > 0.0 && unit <= step_max && step > 0.0 && step_max.is_finite() && step.is_finite();
    // the steps' counts, their doubles and their products with step_min stay exact
    let counts = step_max / unit <= pow2(52);
    let targets = opts.err_target > 0.0 && opts.theta_target > 0.0;
    if !(lengths && counts && targets && order >= 1) {
        return Err(format!(
            "walk: order >= 1, 0 < step_min <= step_max <= 2^52 step_min, 0 < step and targets above 0, not {opts:?}"
        ));
    }
    let Some(last) = hist.last() else {
        return Err("walk: no point to start from".into());
    };
    let mut rep = Report {
        taken: Vec::new(),
        refused: Vec::new(),
        end: End::Reached,
    };
    if (to - last.p).hi == 0.0 {
        return Ok(rep);
    }
    let sign = if (to - last.p).hi < 0.0 { -1.0 } else { 1.0 };
    // the distance from a to b in the direction of travel
    let ahead = |a: DD, b: DD| (b - a).hi * sign;
    // NaN fails the comparison
    if !hist.windows(2).all(|v| ahead(v[0].p, v[1].p) > 0.0) || !to.hi.is_finite() {
        return Err(format!(
            "walk: the history's parameters must increase in the direction of travel, to {}: {:?}",
            to.hi,
            hist.iter().map(|pt| pt.p.hi).collect::<Vec<_>>()
        ));
    }
    let count = |x: f64| ((x / unit).round() as u64).max(1);
    let k_max = count(step_max);
    let mut k = count(step).min(k_max);
    let mut refused = 0;
    loop {
        hist.drain(..hist.len().saturating_sub(order));
        check_states::<P>(hist)?;
        let p0 = hist[hist.len() - 1].p;
        let left = ahead(p0, to);
        // a rest shorter than half a unit joins the last step
        let last = k as f64 * unit >= left - 0.5 * unit;
        let p = if last {
            to
        } else {
            w.land(p0 + DD::from_f64(unit).mul_f(k as f64 * sign))
        };
        let step = ahead(p0, p);
        // NaN fails the comparisons
        if !(step > 0.0 && ahead(p, to) >= 0.0) {
            return Err(format!(
                "walk: a step of {} from p = {} landed at {}, not between there and {}",
                k as f64 * unit,
                p0.hi,
                p.hi,
                to.hi
            ));
        }
        let mut new = {
            let zs: Vec<Vec<&[f64]>> = hist.iter().map(|pt| parts(&pt.z)).collect();
            let pts: Vec<(DD, &[&[f64]])> = hist.iter().zip(&zs).map(|(pt, z)| (pt.p, &z[..])).collect();
            Point {
                p,
                z: lagrange_dd::<P>(&pts, p),
            }
        };
        let pred = new.z.clone();
        // the first solve's distance and contraction: a later one starts from a solution
        let mut first = None;
        let mut solves = 0;
        let why = loop {
            let theta = match w.solve(p, &mut new.z) {
                Ok(theta) => theta,
                Err(why) => break Some(why),
            };
            let (err, _) = *first.get_or_insert_with(|| (w.distance(&pred, &new.z), theta));
            if !err.is_finite() || new.z.iter().flatten().any(|x| !x.is_finite()) {
                break Some("the solution is not finite".into());
            }
            if !theta.is_finite() {
                break Some(format!("Newton's first contraction is {theta}"));
            }
            match w.check(hist, &mut new, err)? {
                Verdict::Take => break None,
                Verdict::Refuse(why) => break Some(why),
                Verdict::Again => {}
                Verdict::Stop(why) => {
                    rep.end = End::Stopped { p, why };
                    return Ok(rep);
                }
            }
            solves += 1;
            if solves >= MAX_AGAIN {
                return Err(format!(
                    "walk: the check asked for more than {MAX_AGAIN} solves at p = {}",
                    p.hi
                ));
            }
        };
        if let Some(why) = why {
            let half = if last { (0.5 * step / unit) as u64 } else { k / 2 };
            rep.refused.push(Refusal {
                p,
                step,
                why: why.clone(),
            });
            if half == 0 {
                rep.end = End::StepTooSmall {
                    p: p0,
                    step_min: unit,
                    why,
                };
                return Ok(rep);
            }
            refused += 1;
            k = half;
            continue;
        }
        let (err, theta) = first.unwrap_or((0.0, 0.0));
        let points = hist.len();
        let r = (err / opts.err_target).max(theta / opts.theta_target);
        let now: f64 = hist.iter().map(|pt| ahead(pt.p, p)).product();
        let d: Vec<f64> = hist[1..].iter().map(|pt| ahead(pt.p, p)).chain([0.0]).collect();
        let least = if points < order { k } else { k.div_ceil(2) };
        let most = if refused > 0 || last { k } else { (2 * k).min(k_max) };
        // r = 0 gives an infinite bound; the product is not 0, since the parameters differ
        k = longest(&d, unit, now / r, least, most);
        hist.push(new);
        let at = Taken {
            p,
            step,
            points,
            err,
            theta,
            refused,
            next: k as f64 * unit,
        };
        rep.taken.push(at);
        refused = 0;
        hist.drain(..hist.len().saturating_sub(order));
        let on = w.taken(hist, &at)?;
        // a step can land there too
        if ahead(p, to) == 0.0 {
            return Ok(rep);
        }
        if !on {
            rep.end = End::Stopped {
                p,
                why: "the caller ended the walk".into(),
            };
            return Ok(rep);
        }
    }
}
