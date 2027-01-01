//! Python bindings of multisolver. A vector in extended precision is a float64 array of shape (parts, n), each number
//! the sum of its parts: 2 parts are double-double, 4 quad-double and 8 octo-double. A single number is a float or a
//! pair (hi, lo).
use multisolver::multidouble::linalg::ld_for;
use multisolver::{Native, Precision, DD};
use numpy::{PyArray1, PyArray2, PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use std::cell::RefCell;

/// run an expression with $P the precision of a number of parts
macro_rules! in_precision {
    ($parts:expr, $P:ident => $e:expr) => {
        match $parts {
            2 => {
                type $P = multisolver::Double;
                $e
            }
            4 => {
                type $P = multisolver::Quad;
                $e
            }
            8 => {
                type $P = multisolver::Octo;
                $e
            }
            p => Err(pyo3::exceptions::PyValueError::new_err(format!(
                "the first axis holds the 2, 4 or 8 parts of each number, not {p}"
            ))),
        }
    };
}

mod confirm;
mod newton;
mod series;
mod walk;
mod weak;
mod zeros;

pyo3::create_exception!(
    _multisolver,
    NotConverged,
    PyRuntimeError,
    "A solve that did not converge. Raised by a caller's solve, it refuses a step of walk or fails a solve of confirm."
);

fn refused(e: String) -> PyErr {
    PyValueError::new_err(e)
}

/// The exceptions of a run's callbacks. The solvers see a text in their place, and the first one is raised again when
/// the run ends. No callback is called after it.
#[derive(Default)]
struct Raised(RefCell<Option<PyErr>>);

impl Raised {
    fn keep<T>(&self, f: impl FnOnce() -> PyResult<T>) -> Result<T, String> {
        if self.0.borrow().is_some() {
            return Err("a callback raised an exception".into());
        }
        f().map_err(|e| {
            let text = e.to_string();
            *self.0.borrow_mut() = Some(e);
            text
        })
    }

    /// `keep` of a solve, whose `NotConverged` is an answer and not an exception
    fn solve<T>(&self, py: Python<'_>, f: impl FnOnce() -> PyResult<T>) -> Result<T, String> {
        let mut why = None;
        let r = self.keep(|| match f() {
            Err(e) if e.is_instance_of::<NotConverged>(py) => {
                why = Some(e.value(py).to_string());
                Ok(None)
            }
            r => r.map(Some),
        })?;
        r.ok_or_else(|| why.unwrap_or_default())
    }

    fn finish<T>(self, r: Result<T, String>) -> PyResult<T> {
        match self.0.into_inner() {
            Some(e) => Err(e),
            None => r.map_err(refused),
        }
    }
}

/// v as a contiguous float64 array, by the package's `_f64`
fn array<'py>(v: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let a = v.py().import("multisolver")?.getattr("_f64")?.call1((v, name))?;
    a.cast_into::<PyArrayDyn<f64>>().map_err(PyErr::from)
}

/// the parts of a (parts, n) array
fn parts(v: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<Vec<f64>>> {
    let a = array(v, name)?;
    let &[p, n] = a.shape() else {
        return Err(PyTypeError::new_err(format!(
            "{name} must have the shape (parts, n), not {:?}",
            a.shape()
        )));
    };
    let r = a.try_readonly()?;
    let s = r.as_slice()?;
    Ok((0..p).map(|q| s[q * n..(q + 1) * n].to_vec()).collect())
}

/// `parts` of a callback's result, of the shape of a state
fn parts_like(v: &Bound<'_, PyAny>, name: &str, p: usize, n: usize) -> PyResult<Vec<Vec<f64>>> {
    let z = parts(v, name)?;
    if z.len() != p || z.iter().any(|q| q.len() != n) {
        let got = (z.len(), z.first().map_or(0, Vec::len));
        return Err(PyValueError::new_err(format!(
            "{name} must have the shape ({p}, {n}), not {got:?}"
        )));
    }
    Ok(z)
}

fn vector<'py>(py: Python<'py>, z: &[impl AsRef<[f64]>]) -> Bound<'py, PyArray2<f64>> {
    let n = z.first().map_or(0, |q| q.as_ref().len());
    let a = PyArray1::from_iter(py, z.iter().flat_map(|q| q.as_ref().iter().copied()));
    a.reshape([z.len(), n]).expect("parts of one length")
}

fn scalars<P: Precision<Native>>(z: &[Vec<f64>]) -> Vec<P::Scalar> {
    let n = z.first().map_or(0, Vec::len);
    let mut raw = vec![0.0; P::PARTS];
    (0..n)
        .map(|i| {
            raw.iter_mut().zip(z).for_each(|(r, q)| *r = q[i]);
            P::from_raw(&raw)
        })
        .collect()
}

fn split<P: Precision<Native>>(x: &[P::Scalar]) -> Vec<Vec<f64>> {
    (0..P::PARTS)
        .map(|q| x.iter().map(|&v| P::part(v, q)).collect())
        .collect()
}

/// a square matrix of shape (n, n), or (k, n, n) with k parts up to `p`, in the layout of `Precision::lu_factor`
fn matrix(v: &Bound<'_, PyAny>, name: &str, p: usize, n: Option<usize>) -> PyResult<(Vec<Vec<f64>>, usize, usize)> {
    let a = array(v, name)?;
    let (k, rows, cols) = match *a.shape() {
        [r, c] => (1, r, c),
        [k, r, c] => (k, r, c),
        _ => (0, 0, 0),
    };
    if k == 0 || k > p || rows != cols || rows == 0 || n.is_some_and(|n| n != rows) {
        let n = n.map_or("n".into(), |n| n.to_string());
        let got = a.shape();
        return Err(PyValueError::new_err(format!(
            "{name} must have the shape ({n}, {n}) or (k, {n}, {n}) with at most {p} parts, not {got:?}"
        )));
    }
    let r = a.try_readonly()?;
    let s = r.as_slice()?;
    let (n, ld) = (rows, ld_for(rows));
    let mut c = vec![vec![0.0; ld * n]; p];
    for (q, c) in c.iter_mut().enumerate().take(k) {
        for i in 0..n {
            for j in 0..n {
                c[j * ld + i] = s[(q * n + i) * n + j];
            }
        }
    }
    Ok((c, n, ld))
}

/// a number given as a float or as a pair (hi, lo)
fn number(v: &Bound<'_, PyAny>, name: &str) -> PyResult<DD> {
    if let Ok((hi, lo)) = v.extract::<(f64, f64)>() {
        return Ok(DD::from_f64(hi) + DD::from_f64(lo));
    }
    let x = v.extract::<f64>().map(DD::from_f64);
    x.map_err(|_| PyTypeError::new_err(format!("{name} must be a float or a pair (hi, lo)")))
}

#[pymodule]
fn _multisolver(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("NotConverged", m.py().get_type::<NotConverged>())?;
    newton::register(m)?;
    weak::register(m)?;
    confirm::register(m)?;
    walk::register(m)?;
    zeros::register(m)?;
    series::register(m)
}
