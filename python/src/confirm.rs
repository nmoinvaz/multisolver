//! The test of a solve from other starts and on a finer grid, on a state that is any Python object
use crate::{number, Raised};
use multisolver::confirm::{confirm as run, ConfirmOpts, Resolve};
use multisolver::DD;
use pyo3::prelude::*;

struct Functions<'a, 'py> {
    py: Python<'py>,
    solve: &'a Bound<'py, PyAny>,
    number: &'a Bound<'py, PyAny>,
    moved: &'a Bound<'py, PyAny>,
    raised: &'a Raised,
}

impl<'py> Resolve for Functions<'_, 'py> {
    type State = Bound<'py, PyAny>;
    fn number(&self, at: &Self::State) -> DD {
        let x = self.raised.keep(|| number(&self.number.call1((at,))?, "the number"));
        x.unwrap_or(DD::from_f64(f64::NAN))
    }
    fn moved(&self, at: &Self::State, to: DD) -> Self::State {
        let s = self.raised.keep(|| self.moved.call1((at, (to.hi, to.lo))));
        s.unwrap_or_else(|_| at.clone())
    }
    fn solve(&mut self, start: &Self::State, finer: bool) -> Result<Self::State, String> {
        self.raised.solve(self.py, || self.solve.call1((start, finer)))
    }
}

/// One solve of confirm
#[pyclass(frozen, get_all, module = "multisolver")]
#[derive(Clone)]
struct Trial {
    finer: bool,
    /// the number it started from, as (hi, lo)
    start: (f64, f64),
    /// the number it returned, or None
    end: Option<(f64, f64)>,
    /// why it returned none
    why: Option<String>,
}

/// What confirm found
#[pyclass(frozen, get_all, module = "multisolver")]
struct Confirmation {
    accepted: bool,
    /// from above and from below on the grid itself, then on the finer grid
    trials: Vec<Trial>,
    /// the difference of the two answers on one grid: what the start leaves in the answer
    by_start: f64,
    /// the largest difference of the finer grid's answer from the others: the grid's error
    by_grid: f64,
    /// the largest difference of all
    spread: f64,
    /// the finer grid's solution, or None
    state: Option<Py<PyAny>>,
}

#[pymethods]
impl Confirmation {
    fn __repr__(&self) -> String {
        let a = if self.accepted { "True" } else { "False" };
        format!(
            "Confirmation(accepted={a}, by_start={:.1e}, by_grid={:.1e})",
            self.by_start, self.by_grid
        )
    }
}

/// Whether a solve has fixed the number it was made for. Three solves must return the same one: two from the number
/// moved up and down by `push` of itself, and one on a finer grid.
///
/// solve(start, finer) returns a solved state or raises NotConverged. number(state) returns the number, a float or a
/// pair (hi, lo). moved(state, to) returns the state with the number set to the pair `to`. A state can be any object.
/// The answers may differ by `tol` of the number, or of `scale` where that is larger.
#[pyfunction]
#[pyo3(signature = (solve, number, moved, at, *, push=1e-3, tol=1e-6, scale=0.0))]
#[allow(clippy::too_many_arguments)]
fn confirm<'py>(
    py: Python<'py>,
    solve: &Bound<'py, PyAny>,
    number: &Bound<'py, PyAny>,
    moved: &Bound<'py, PyAny>,
    at: &Bound<'py, PyAny>,
    push: f64,
    tol: f64,
    scale: f64,
) -> PyResult<Confirmation> {
    let raised = Raised::default();
    let mut f = Functions {
        py,
        solve,
        number,
        moved,
        raised: &raised,
    };
    let r = run(&mut f, at, &ConfirmOpts { push, tol, scale });
    let c = raised.finish(r)?;
    Ok(Confirmation {
        accepted: c.accepted,
        by_start: c.by_start,
        by_grid: c.by_grid,
        spread: c.spread(),
        trials: c
            .trials
            .into_iter()
            .map(|t| Trial {
                finer: t.finer,
                start: (t.start.hi, t.start.lo),
                end: t.end.as_ref().ok().map(|x| (x.hi, x.lo)),
                why: t.end.err(),
            })
            .collect(),
        state: c.state.map(Bound::unbind),
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Trial>()?;
    m.add_class::<Confirmation>()?;
    m.add_function(wrap_pyfunction!(confirm, m)?)
}
