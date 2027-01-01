//! Newton's method on a residual and a Jacobian given as Python functions
use crate::{matrix, parts, parts_like, refused, scalars, vector, Raised};
use multisolver::newton::{newton as full, newton_chord, newton_lowered, Damping, Lower, NewtonOpts, Scaling, Stop};
use multisolver::{Native, Precision, Problem};
use numpy::PyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

struct Functions<'a, 'py> {
    py: Python<'py>,
    n: usize,
    residual: &'a Bound<'py, PyAny>,
    jacobian: &'a Bound<'py, PyAny>,
    raised: &'a Raised,
}

impl<P: Precision<Native>> Problem<P> for Functions<'_, '_> {
    fn len(&self) -> usize {
        self.n
    }
    fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<P::Scalar>, String> {
        self.raised.keep(|| {
            let f = self.residual.call1((vector(self.py, z),))?;
            Ok(scalars::<P>(&parts_like(&f, "the residual", P::PARTS, self.n)?))
        })
    }
    fn jacobian(&self, z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        self.raised.keep(|| {
            let j = self.jacobian.call1((vector(self.py, z),))?;
            let (c, _, ld) = matrix(&j, "the Jacobian", P::PARTS, Some(self.n))?;
            Ok((c, ld))
        })
    }
}

/// What newton did. `stop` is one of tol, tol_dz, floor, slow, refused, not_finite, no_decrease and max_iter.
#[pyclass(frozen, get_all, module = "multisolver")]
pub struct NewtonResult {
    /// the last iterate, of the start's shape
    pub z: Py<PyArray2<f64>>,
    pub converged: bool,
    stop: &'static str,
    /// max |F| at the start and after each step
    fnorm: Vec<f64>,
    /// the damping factor of each step
    scale: Vec<f64>,
    /// the contraction of each step
    pub theta: Vec<f64>,
    /// the norm of the correction left after each step, with the correction rule
    dz_bar: Vec<f64>,
    /// the first row of F that is not finite, with the stop not_finite
    non_finite_row: Option<usize>,
}

#[pymethods]
impl NewtonResult {
    pub fn __repr__(&self) -> String {
        let f = self.fnorm.last().copied().unwrap_or(f64::NAN);
        let c = if self.converged { "True" } else { "False" };
        format!(
            "NewtonResult(converged={c}, stop='{}', steps={}, max|F|={f:.1e})",
            self.stop,
            self.scale.len()
        )
    }
}

/// Solve F(z) = 0 from z0 of shape (parts, n) by Newton's method with damping.
///
/// residual(z) returns F in the shape of z. jacobian(z) returns dF/dz of shape (n, n) in float64, or (k, n, n) with up
/// to as many parts as z; with fewer parts the steps converge more slowly, to the accuracy of the residual all the same.
/// factor="f64" or "dd" factors the Jacobian in that precision only, at a fraction of the cost. every=k forms it every
/// k steps.
#[pyfunction]
#[pyo3(signature = (residual, jacobian, z0, *, factor=None, every=1, tol=1e-28, tol_dz=0.0, floor_cut=0.0,
    floor_dz=1e-12, slow_steps=0, max_iter=20, max_halvings=10, lambda0=1.0, armijo=1e-4, damping="correction",
    scaling=None))]
#[allow(clippy::too_many_arguments)]
fn newton(
    py: Python<'_>,
    residual: &Bound<'_, PyAny>,
    jacobian: &Bound<'_, PyAny>,
    z0: &Bound<'_, PyAny>,
    factor: Option<&str>,
    every: usize,
    tol: f64,
    tol_dz: f64,
    floor_cut: f64,
    floor_dz: f64,
    slow_steps: usize,
    max_iter: usize,
    max_halvings: usize,
    lambda0: f64,
    armijo: f64,
    damping: &str,
    scaling: Option<f64>,
) -> PyResult<NewtonResult> {
    let damping = match damping {
        "correction" => Damping::Correction,
        "residual" => Damping::Residual,
        "armijo" => Damping::Armijo,
        "own" => Damping::Own,
        d => {
            return Err(refused(format!(
                "damping must be correction, residual, armijo or own, not {d}"
            )))
        }
    };
    let lower = match factor {
        None => None,
        Some("dd") => Some(Lower::Double),
        Some("f64") => Some(Lower::F64),
        Some(f) => return Err(refused(format!("factor must be None, 'dd' or 'f64', not {f}"))),
    };
    if lower.is_some() && every != 1 {
        return Err(PyValueError::new_err("factor and every cannot be combined"));
    }
    let opts = NewtonOpts {
        tol,
        tol_dz,
        floor_cut,
        floor_dz,
        slow_steps,
        max_iter,
        max_halvings,
        lambda0,
        armijo,
        damping,
        scaling: scaling.map_or(Scaling::None, |floor| Scaling::Iterates { floor }),
        par: true,
    };
    let mut z = parts(z0, "z0")?;
    let n = z.first().map_or(0, Vec::len);
    if n == 0 {
        return Err(PyValueError::new_err("z0 has no unknowns"));
    }
    let raised = Raised::default();
    let f = Functions {
        py,
        n,
        residual,
        jacobian,
        raised: &raised,
    };
    let r = in_precision!(z.len(), P => Ok(match lower {
        Some(to) => newton_lowered::<P, _>(&f, &mut z, &opts, to),
        None if every == 1 => full::<P, _>(&f, &mut z, &opts),
        None => newton_chord::<P, _>(&f, &mut z, &opts, every),
    }))?;
    let r = raised.finish(r)?;
    Ok(NewtonResult {
        z: vector(py, &z).unbind(),
        converged: r.converged,
        stop: match r.stop {
            Stop::Tol => "tol",
            Stop::TolDz => "tol_dz",
            Stop::Floor { .. } => "floor",
            Stop::Slow { .. } => "slow",
            Stop::Refused => "refused",
            Stop::NotFinite => "not_finite",
            Stop::NoDecrease => "no_decrease",
            Stop::Observer => "observer",
            Stop::MaxIter => "max_iter",
        },
        fnorm: r.fnorm,
        scale: r.scale,
        theta: r.theta,
        dz_bar: r.dz_bar,
        non_finite_row: r.non_finite_row,
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NewtonResult>()?;
    m.add_function(wrap_pyfunction!(newton, m)?)
}
