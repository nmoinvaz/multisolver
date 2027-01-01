//! The weakest directions of a matrix, and how far a number of the solution can drift along them
use crate::{array, matrix, parts_like, refused, scalars, split, vector};
use multisolver::multidouble::precision::TransposeSolve;
use multisolver::subspace::{weak_pairs, Drift as Report, Factors, WeakPairs};
use multisolver::{Double, Native, Octo, Precision, Quad};
use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;

/// How far a number moves for a residual of 2-norm 1
#[pyclass(frozen, get_all, module = "multisolver")]
struct Drift {
    /// for a residual along each left direction, weakest first
    along: Vec<f64>,
    /// for the worst residual at right angles to all of these
    rest: f64,
    /// for the worst residual of all
    most: f64,
}

#[pymethods]
impl Drift {
    fn __repr__(&self) -> String {
        format!(
            "Drift(along={:?}, rest={:e}, most={:e})",
            self.along, self.rest, self.most
        )
    }
}

struct Held<P: TransposeSolve<Native>>(Factors<P>, WeakPairs<P>);

enum Any {
    Double(Box<Held<Double>>),
    Quad(Box<Held<Quad>>),
    Octo(Box<Held<Octo>>),
}

/// The weakest directions of a matrix A, weakest first: A right[i] = sigma[i] left[i]
#[pyclass(frozen, module = "multisolver")]
struct Weak {
    held: Any,
    n: usize,
}

macro_rules! held {
    ($s:expr, $h:ident, $P:ident => $e:expr) => {
        match &$s.held {
            Any::Double($h) => {
                type $P = Double;
                $e
            }
            Any::Quad($h) => {
                type $P = Quad;
                $e
            }
            Any::Octo($h) => {
                type $P = Octo;
                $e
            }
        }
    };
}

fn stack<'py, P: Precision<Native>>(py: Python<'py>, v: &[Vec<P::Scalar>]) -> Bound<'py, PyArray3<f64>> {
    let all: Vec<f64> = v.iter().flat_map(|x| split::<P>(x).concat()).collect();
    let n = v.first().map_or(0, Vec::len);
    let a = PyArray1::from_vec(py, all);
    a.reshape([v.len(), P::PARTS, n]).expect("vectors of one length")
}

#[pymethods]
impl Weak {
    /// the singular values, of shape (parts, count)
    #[getter]
    fn sigma<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        held!(self, h, P => vector(py, &split::<P>(&h.1.sigma)))
    }
    /// the directions of the unknowns, of shape (count, parts, n)
    #[getter]
    fn right<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        held!(self, h, P => stack::<P>(py, &h.1.right))
    }
    /// the directions of the equations, of shape (count, parts, n)
    #[getter]
    fn left<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        held!(self, h, P => stack::<P>(py, &h.1.left))
    }
    /// How far the number g . z of the solution moves for a residual of 2-norm 1: g is the index of an unknown, or a
    /// vector of shape (n,) or (parts, n). The residual of a finished solve times `most` is the number's uncertainty.
    fn drift(&self, g: &Bound<'_, PyAny>) -> PyResult<Drift> {
        held!(self, h, P => {
            let mut z = vec![vec![0.0; self.n]; split::<P>(&[]).len()];
            if let Ok(k) = g.extract::<usize>() {
                *z[0].get_mut(k).ok_or_else(|| PyIndexError::new_err(format!("unknown {k} of {}", self.n)))? = 1.0;
            } else {
                let a = array(g, "g")?;
                if *a.shape() == [self.n] {
                    z[0] = a.try_readonly()?.as_slice()?.to_vec();
                } else {
                    z = parts_like(g, "g", z.len(), self.n)?;
                }
            }
            let Report { along, rest, most } = h.1.drift(&h.0, &scalars::<P>(&z));
            Ok(Drift { along, rest, most })
        })
    }
}

fn find<P: TransposeSolve<Native>>(
    a: &Bound<'_, PyAny>,
    w: usize,
    iters: usize,
    seed: u64,
) -> PyResult<(Held<P>, usize)> {
    let (c, n, ld) = matrix(a, "a", P::PARTS, None)?;
    if w == 0 || w > n {
        return Err(PyValueError::new_err(format!("count must lie in 1 to {n}, not {w}")));
    }
    let lu = P::lu_factor(n, ld, c, true).map_err(refused)?;
    let f = Factors::<P> { n, lu, norm1: 0.0 };
    let p = weak_pairs(&f, w, iters, seed);
    Ok((Held(f, p), n))
}

/// The `count` weakest directions of the square matrix a, by `iters` rounds of inverse iteration, computed with `parts`
/// parts. a has the shape (n, n) or (k, n, n) with k parts, and is taken as exact.
#[pyfunction]
#[pyo3(signature = (a, count=3, *, parts=2, iters=8, seed=1))]
fn weak_directions(a: &Bound<'_, PyAny>, count: usize, parts: usize, iters: usize, seed: u64) -> PyResult<Weak> {
    let (held, n) = match parts {
        2 => find::<Double>(a, count, iters, seed).map(|(h, n)| (Any::Double(h.into()), n)),
        4 => find::<Quad>(a, count, iters, seed).map(|(h, n)| (Any::Quad(h.into()), n)),
        8 => find::<Octo>(a, count, iters, seed).map(|(h, n)| (Any::Octo(h.into()), n)),
        p => Err(PyValueError::new_err(format!("parts must be 2, 4 or 8, not {p}"))),
    }?;
    Ok(Weak { held, n })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Drift>()?;
    m.add_class::<Weak>()?;
    m.add_function(wrap_pyfunction!(weak_directions, m)?)
}
