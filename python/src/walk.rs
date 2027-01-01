//! Continuation of a branch in its parameter, with the solve given as a Python function
use crate::newton::NewtonResult;
use crate::{number, parts, parts_like, vector, NotConverged, Raised};
use multisolver::walk::{walk as run, Point, Taken, Verdict, Walk, WalkOpts};
use multisolver::{Native, Precision, DD};
use numpy::PyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyString};

type Pair = (f64, f64);

struct Functions<'a, 'py> {
    py: Python<'py>,
    solve: &'a Bound<'py, PyAny>,
    check: Option<&'a Bound<'py, PyAny>>,
    taken: Option<&'a Bound<'py, PyAny>>,
    shape: (usize, usize),
    path: Vec<(Pair, Py<PyArray2<f64>>)>,
    raised: &'a Raised,
}

fn pair(x: DD) -> Pair {
    (x.hi, x.lo)
}

impl<P: Precision<Native>> Walk<P> for Functions<'_, '_> {
    fn solve(&mut self, p: DD, z: &mut Vec<Vec<f64>>) -> Result<f64, String> {
        let (np, n) = self.shape;
        let (x, theta) = self.raised.solve(self.py, || {
            let r = self.solve.call1((pair(p), vector(self.py, z)))?;
            if let Ok(r) = r.cast::<NewtonResult>() {
                let r = r.get();
                if !r.converged {
                    return Err(NotConverged::new_err(r.__repr__()));
                }
                let z = parts_like(r.z.bind(self.py).as_any(), "the solution", np, n)?;
                return Ok((z, r.theta.first().copied().unwrap_or(0.0)));
            }
            if let Ok((x, theta)) = r.extract::<(Bound<'_, PyAny>, f64)>() {
                return Ok((parts_like(&x, "the solution", np, n)?, theta));
            }
            Ok((parts_like(&r, "the solution", np, n)?, 0.0))
        })?;
        *z = x;
        Ok(theta)
    }

    fn check(&mut self, _hist: &mut [Point], new: &mut Point, err: f64) -> Result<Verdict, String> {
        let Some(check) = self.check else {
            return Ok(Verdict::Take);
        };
        self.raised.keep(|| {
            let r = check.call1((pair(new.p), vector(self.py, &new.z), err))?;
            if let Ok(why) = r.cast::<PyString>() {
                return Ok(Verdict::Refuse(why.to_string()));
            }
            match r.cast::<PyBool>() {
                Ok(b) if b.is_true() => Ok(Verdict::Take),
                Ok(_) => Ok(Verdict::Refuse("the check said no".into())),
                Err(_) => Err(PyValueError::new_err(
                    "check must return True, False or the reason of a refusal",
                )),
            }
        })
    }

    fn taken(&mut self, hist: &mut [Point], at: &Taken) -> Result<bool, String> {
        let new = hist.last().expect("the point taken");
        let z = vector(self.py, &new.z);
        self.path.push((pair(new.p), z.clone().unbind()));
        let Some(taken) = self.taken else { return Ok(true) };
        self.raised.keep(|| {
            let r = taken.call1((pair(new.p), z, Step::of(at)))?;
            Ok(!r.cast::<PyBool>().is_ok_and(|b| !b.is_true()))
        })
    }
}

/// One step of walk
#[pyclass(frozen, get_all, module = "multisolver")]
#[derive(Clone)]
struct Step {
    p: Pair,
    /// the step's length
    step: f64,
    /// the distance of the solution from its prediction
    err: f64,
    /// Newton's first contraction
    theta: f64,
    /// the refused steps before it
    refused: usize,
    /// the next step's length
    next: f64,
}

impl Step {
    fn of(t: &Taken) -> Self {
        Step {
            p: pair(t.p),
            step: t.step,
            err: t.err,
            theta: t.theta,
            refused: t.refused,
            next: t.next,
        }
    }
}

/// What walk did
#[pyclass(frozen, get_all, module = "multisolver")]
struct WalkResult {
    /// whether it came to the parameter asked for
    reached: bool,
    /// how it ended
    end: String,
    /// the points taken, each (p, z)
    path: Vec<(Pair, Py<PyArray2<f64>>)>,
    steps: Vec<Step>,
    /// the refused steps, each (p, length, reason)
    refused: Vec<(Pair, f64, String)>,
}

/// Follow a branch F(z, p) = 0 from the solved points, a list of (p, z) in the order of travel, to the parameter `to`.
///
/// solve(p, z) is called with p as a pair (hi, lo) and a prediction z of shape (parts, n). It returns newton's result,
/// or a solution z, or (z, theta) with Newton's first contraction. Raising NotConverged halves the step. Without a
/// contraction set err_target, which bounds the predictions' error. check(p, z, err) returns True to take a point, or
/// False or a reason to refuse it. taken(p, z, step) is called after each point taken and ends the walk by returning
/// False.
#[pyfunction]
#[pyo3(signature = (solve, points, to, *, check=None, taken=None, order=4, step=0.0625, step_min=1.0 / 4096.0,
    step_max=1.0, theta_target=0.125, err_target=f64::INFINITY))]
#[allow(clippy::too_many_arguments)]
fn walk<'py>(
    py: Python<'py>,
    solve: &Bound<'py, PyAny>,
    points: Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>,
    to: &Bound<'py, PyAny>,
    check: Option<&Bound<'py, PyAny>>,
    taken: Option<&Bound<'py, PyAny>>,
    order: usize,
    step: f64,
    step_min: f64,
    step_max: f64,
    theta_target: f64,
    err_target: f64,
) -> PyResult<WalkResult> {
    let point = |(p, z): &(Bound<'py, PyAny>, Bound<'py, PyAny>)| {
        Ok(Point {
            p: number(p, "p")?,
            z: parts(z, "z")?,
        })
    };
    let mut hist = points.iter().map(point).collect::<PyResult<Vec<_>>>()?;
    let Some(first) = hist.first() else {
        return Err(PyValueError::new_err("walk needs a solved point to start from"));
    };
    let shape = (first.z.len(), first.z.first().map_or(0, Vec::len));
    let raised = Raised::default();
    let mut f = Functions {
        py,
        solve,
        check,
        taken,
        shape,
        path: Vec::new(),
        raised: &raised,
    };
    let opts = WalkOpts {
        order,
        step,
        step_min,
        step_max,
        theta_target,
        err_target,
    };
    let to = number(to, "to")?;
    let r = in_precision!(shape.0, P => Ok(run::<P, _>(&mut f, &mut hist, to, &opts)))?;
    let path = f.path;
    let r = raised.finish(r)?;
    Ok(WalkResult {
        reached: r.reached(),
        end: r.end.to_string(),
        path,
        steps: r.taken.iter().map(Step::of).collect(),
        refused: r.refused.into_iter().map(|x| (pair(x.p), x.step, x.why)).collect(),
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Step>()?;
    m.add_class::<WalkResult>()?;
    m.add_function(wrap_pyfunction!(walk, m)?)
}
