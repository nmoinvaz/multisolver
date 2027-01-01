//! Counting and finding the zeros of an analytic function
use crate::Raised;
use multisolver::circle::{circle as on_circle, CircleOpts};
use multisolver::multidouble::explog::ln_f64;
use multisolver::multidouble::real::{atan2, hypot};
use multisolver::winding::{muller as by_muller, winding as around, WindOpts, C64};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyComplexMethods};

fn of<'py>(py: Python<'py>, z: C64) -> Bound<'py, PyComplex> {
    PyComplex::from_doubles(py, z.0, z.1)
}

fn point(z: &Bound<'_, PyComplex>) -> C64 {
    (z.real(), z.imag())
}

/// (ln|g|, arg g) of a function that returns this pair or the complex value g
fn value<'a>(py: Python<'a>, g: &'a Bound<'a, PyAny>, raised: &'a Raised) -> impl Fn(C64) -> Result<C64, String> + 'a {
    move |z| {
        raised.keep(|| {
            let v = g.call1((of(py, z),))?;
            if let Ok(pair) = v.extract::<(f64, f64)>() {
                return Ok(pair);
            }
            let w = v.call_method0("__complex__");
            let w = w.or_else(|_| v.py().get_type::<PyComplex>().call1((&v,)));
            let w = w.map_err(|_| PyTypeError::new_err("g must return a complex number or the pair (ln|g|, arg g)"))?;
            let (re, im) = point(w.cast::<PyComplex>()?);
            // not the platform's functions, whose last digits differ between machines
            let size = hypot(re, im);
            let ln = if size == 0.0 { f64::NEG_INFINITY } else { ln_f64(size) };
            Ok((ln, atan2(im, re)))
        })
    }
}

/// What winding found
#[pyclass(frozen, get_all, module = "multisolver")]
struct Winding {
    /// the winding number, the count of the zeros less the poles inside, before rounding to a whole number
    turns: f64,
    /// whether the samples are close enough to trust it
    resolved: bool,
    evals: usize,
    /// the largest step of arg g between two samples
    largest_step: f64,
}

/// The winding number of g along the closed polygon through `vertices`, complex numbers in order. g(z) returns a
/// complex number, or the pair (ln|g|, arg g) where g would overflow.
#[pyfunction]
#[pyo3(signature = (g, vertices, *, h0=0.4, tol=std::f64::consts::FRAC_PI_4, alias=std::f64::consts::FRAC_PI_2,
    hmin=1e-4, neighbours=3, max_evals=200_000))]
#[allow(clippy::too_many_arguments)]
fn winding(
    py: Python<'_>,
    g: &Bound<'_, PyAny>,
    vertices: Vec<Bound<'_, PyAny>>,
    h0: f64,
    tol: f64,
    alias: f64,
    hmin: f64,
    neighbours: usize,
    max_evals: usize,
) -> PyResult<Winding> {
    let complex = py.get_type::<PyComplex>();
    let v = vertices
        .iter()
        .map(|z| Ok(point(complex.call1((z,))?.cast::<PyComplex>()?)));
    let v = v.collect::<PyResult<Vec<C64>>>()?;
    let raised = Raised::default();
    let opts = WindOpts {
        h0,
        tol,
        alias,
        hmin,
        neighbours,
        max_evals,
        ..WindOpts::default()
    };
    let r = around(value(py, g, &raised), &v, &opts);
    let w = raised.finish(r)?;
    Ok(Winding {
        turns: w.turns,
        resolved: w.resolved,
        evals: w.evals,
        largest_step: w.largest_step,
    })
}

/// What circle found
#[pyclass(frozen, module = "multisolver")]
struct Circle {
    zeros: Vec<C64>,
    /// the winding number on the circle
    #[pyo3(get)]
    turns: f64,
    #[pyo3(get)]
    resolved: bool,
    #[pyo3(get)]
    evals: usize,
    /// the error estimate of each zero
    #[pyo3(get)]
    zeros_err: Vec<f64>,
}

#[pymethods]
impl Circle {
    /// the zeros inside, when there are few enough to locate
    #[getter]
    fn zeros<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, PyComplex>> {
        self.zeros.iter().map(|&z| of(py, z)).collect()
    }
}

/// The zeros of g inside the circle |z - c| = r: their number from the winding, and their places. g is as in winding.
#[pyfunction]
#[pyo3(signature = (g, c, r, *, n0=16, tol=std::f64::consts::FRAC_PI_4, alias=std::f64::consts::FRAC_PI_2,
    neighbours=3, min_arc=1e-6, max_evals=20_000, max_zeros=6))]
#[allow(clippy::too_many_arguments)]
fn circle(
    py: Python<'_>,
    g: &Bound<'_, PyAny>,
    c: &Bound<'_, PyAny>,
    r: f64,
    n0: usize,
    tol: f64,
    alias: f64,
    neighbours: usize,
    min_arc: f64,
    max_evals: usize,
    max_zeros: usize,
) -> PyResult<Circle> {
    let c = point(py.get_type::<PyComplex>().call1((c,))?.cast::<PyComplex>()?);
    let raised = Raised::default();
    let opts = CircleOpts {
        n0,
        tol,
        alias,
        neighbours,
        min_arc,
        max_evals,
        max_zeros,
    };
    let out = on_circle(value(py, g, &raised), c, r, &opts);
    let w = raised.finish(out)?;
    Ok(Circle {
        zeros: w.zeros,
        turns: w.turns,
        resolved: w.resolved,
        evals: w.evals,
        zeros_err: w.zeros_err,
    })
}

/// A zero of g near z0 by Muller's method, from z0 - h, z0 + h and z0, to steps of at most tol max(1, |z|). g is as in
/// winding. Raises ValueError when it does not converge.
#[pyfunction]
#[pyo3(signature = (g, z0, h, *, tol=1e-12, max_iter=50))]
fn muller<'py>(
    py: Python<'py>,
    g: &Bound<'py, PyAny>,
    z0: &Bound<'py, PyAny>,
    h: f64,
    tol: f64,
    max_iter: usize,
) -> PyResult<Bound<'py, PyComplex>> {
    let z0 = point(py.get_type::<PyComplex>().call1((z0,))?.cast::<PyComplex>()?);
    let raised = Raised::default();
    let r = by_muller(value(py, g, &raised), z0, h, tol, max_iter);
    Ok(of(py, raised.finish(r)?))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Winding>()?;
    m.add_class::<Circle>()?;
    m.add_function(wrap_pyfunction!(winding, m)?)?;
    m.add_function(wrap_pyfunction!(circle, m)?)?;
    m.add_function(wrap_pyfunction!(muller, m)?)
}
